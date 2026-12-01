"""Persistent ACP subprocess client for Google Antigravity (``agy``).

Keeps a long-lived ``agy acp --stdio`` child process alive across turns so Hermes
Agent can use Antigravity models (especially Gemini 4 Neon and Gemini 4 Hydrogen)
as its main model without paying process-spawn + handshake latency on every turn.

One persistent ``agy acp`` process multiplexes multiple concurrent sessions via
JSON-RPC 2.0 request IDs and ``session/update`` ``sessionId`` routing, closes
completed sessions with ``session/close``, and automatically respawns if the
subprocess exits unexpectedly.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import json
import logging
import os
import queue
import re
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)

ACP_MARKER_BASE_URL = "acp://agy"
PROVIDER_NAME = "agy-acp"
PROVIDER_PREFIXES = ("agy-acp/", "agy/", "antigravity/", "antigravity-acp/", "google-antigravity/")

_DEFAULT_TIMEOUT_SECONDS = 900.0
_DEFAULT_INIT_TIMEOUT_SECONDS = 30.0
_DEFAULT_CLOSE_TIMEOUT_SECONDS = 3.0
_DEFAULT_CONTEXT_LENGTH = 1_048_576
_MAX_STICKY_SESSIONS = 4
_STICKY_SESSION_IDLE_TTL_SECONDS = 1800.0

DEFAULT_MODEL = "gemini-4-neon"
DEFAULT_AUX_MODEL = "gemini-4-hydrogen"

# Curated fallback list: pure model IDs only (reasoning effort is configured separately).
FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-hydrogen",
)

# Short, human-friendly model aliases for `/model <alias>` and config.yaml.
MODEL_ALIASES: dict[str, str] = {
    "neon": "gemini-4-neon",
    "hydrogen": "gemini-4-hydrogen",
    "carbon": "gemini-4-carbon",
}

_VALID_EFFORTS = ("low", "medium", "high", "xhigh")
_EFFORT_SUFFIX_RE = re.compile(r"^(gemini-4-(?:neon|hydrogen|carbon)|claude-(?:opus|sonnet)-5-5)-(low|medium|high|xhigh)$")
_DATA_URI_RE = re.compile(r"^data:(?P<mime>image/[a-zA-Z0-9.+-]+);base64,(?P<data>.+)$", re.DOTALL)

_ROLE_LABELS = {
    "system": "System",
    "developer": "System",
    "user": "User",
    "assistant": "Assistant",
    "tool": "Tool",
    "context": "Context",
}

_INITIALIZE_PARAMS = {
    "protocolVersion": 1,
    "clientCapabilities": {},
    "clientInfo": {"name": "hermes-agy-provider", "title": "Hermes AGY Provider", "version": "1.0.0"},
}

_PROMPT_PREAMBLE = (
    "You are acting strictly as the underlying LLM backend for Hermes Agent.",
    "Do NOT invoke any of your own built-in tools (file read/write, shell/terminal, web search, browser, MCP, subagents, etc.).",
    "All tool execution is owned by Hermes Agent.",
    "If a Hermes tool is needed, emit ONLY <tool_call>{...}</tool_call> blocks using the exact OpenAI function-call JSON shape.",
    "If no tool is needed, answer the user directly and concisely.",
)

# Sentinel injected into pending queues when the child process exits.
_EOF_SENTINEL = object()

# Process-wide pool of persistent `agy acp` subprocesses keyed by (command, args_tuple, cwd).
_PROCESS_POOL: dict[tuple[str, tuple[str, ...], str], "PersistentAgyACPProcess"] = {}
_PROCESS_POOL_LOCK = threading.Lock()


def resolve_agy_command() -> str:
    return (
        os.getenv("HERMES_AGY_ACP_COMMAND", "").strip()
        or os.getenv("AGY_CLI_PATH", "").strip()
        or "agy"
    )


def resolve_agy_args() -> list[str]:
    raw = os.getenv("HERMES_AGY_ACP_ARGS", "").strip()
    if raw:
        return shlex.split(raw)
    return ["acp", "--stdio", "--include-default-customizations=false"]


def _resolve_cwd(acp_cwd: str | None = None) -> str:
    if acp_cwd:
        return str(Path(acp_cwd).resolve())
    try:
        from agent.runtime_cwd import resolve_agent_cwd

        return str(Path(resolve_agent_cwd()).resolve())
    except Exception:
        return str(Path.cwd().resolve())


def _windows_creation_flags() -> int:
    try:
        from hermes_cli._subprocess_compat import windows_hide_flags

        return windows_hide_flags()
    except Exception:
        if sys.platform == "win32":
            return getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return 0


def _build_subprocess_env() -> dict[str, str]:
    try:
        from tools.environments.local import hermes_subprocess_env

        env = hermes_subprocess_env(inherit_credentials=True)
    except Exception:
        env = dict(os.environ)

    # Ensure HOME / Windows profile dirs remain intact so `agy` finds ~/.gemini/antigravity-cli/.
    home = os.environ.get("HOME", "").strip() or os.path.expanduser("~")
    if home and home != "~":
        env["HOME"] = home
    else:
        env.setdefault("HOME", tempfile.gettempdir())

    for key in ("USERPROFILE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME"):
        if val := os.environ.get(key):
            env.setdefault(key, val)

    try:
        from hermes_constants import apply_subprocess_home_env

        apply_subprocess_home_env(env)
    except Exception:
        pass
    return env


def _effective_timeout(timeout: Any) -> float:
    if isinstance(timeout, (int, float)) and timeout > 0:
        return float(timeout)
    candidates = [getattr(timeout, attr, None) for attr in ("read", "write", "connect", "pool", "timeout")]
    return max((float(v) for v in candidates if isinstance(v, (int, float)) and v > 0), default=_DEFAULT_TIMEOUT_SECONDS)


def split_model_and_effort(
    model: str | None, *, reasoning_effort: str | None = None
) -> tuple[str, str | None]:
    """Resolve provider prefixes and aliases into ``(base_model_id, thought_level)``.

    Models and reasoning effort are kept separate. If a legacy suffixed model ID
    (e.g. ``gemini-4-neon-high``) is passed, its suffix is split into the effort
    component unless an explicit ``reasoning_effort`` was already provided.
    """
    raw = str(model or "").strip()
    lower = raw.lower()
    for prefix in PROVIDER_PREFIXES:
        if lower.startswith(prefix):
            raw = raw[len(prefix):].strip()
            lower = raw.lower()
            break

    suffix_effort: str | None = None
    if not raw or lower in ("agy-acp", "agy", "antigravity", "antigravity-acp", "default"):
        base_model = DEFAULT_MODEL
    elif lower in MODEL_ALIASES:
        base_model = MODEL_ALIASES[lower]
    else:
        m = _EFFORT_SUFFIX_RE.match(lower)
        if m:
            base_model = m.group(1)
            suffix_effort = m.group(2)
        else:
            base_model = raw

    effort = (
        _normalize_effort(reasoning_effort)
        or suffix_effort
        or _normalize_effort(os.getenv("HERMES_AGY_THOUGHT_LEVEL", ""))
    )
    return base_model, effort


def normalize_model_name(model: str | None, *, reasoning_effort: str | None = None) -> str:
    """Return the canonical base model ID (without effort suffix)."""
    base_model, _ = split_model_and_effort(model, reasoning_effort=reasoning_effort)
    return base_model


def _normalize_effort(effort: Any) -> str | None:
    if not isinstance(effort, str):
        return None
    val = effort.strip().lower()
    if val in _VALID_EFFORTS:
        return val
    if val in ("max", "extra"):
        return "xhigh"
    return None


def _extract_reasoning_effort(kwargs: dict[str, Any]) -> str | None:
    if effort := _normalize_effort(kwargs.get("reasoning_effort")):
        return effort
    extra_body = kwargs.get("extra_body")
    if isinstance(extra_body, dict):
        if effort := _normalize_effort(extra_body.get("reasoning_effort")):
            return effort
        reasoning = extra_body.get("reasoning")
        if isinstance(reasoning, dict):
            if reasoning.get("enabled") is False:
                return "low"
            if effort := _normalize_effort(reasoning.get("effort")):
                return effort
    return None


def _prioritize_models(model_ids: list[str]) -> list[str]:
    """Order Neon and Hydrogen models first; optionally filter to Neon/Hydrogen via env var."""
    only_nh = os.getenv("HERMES_AGY_ONLY_NEON_HYDROGEN", "").strip().lower() in ("1", "true", "yes")
    seen: set[str] = set()
    neon: list[str] = []
    hydrogen: list[str] = []
    others: list[str] = []
    for mid in model_ids:
        clean = str(mid or "").strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        low = clean.lower()
        if low == "gemini-4-neon":
            neon.append(clean)
        elif low == "gemini-4-hydrogen":
            hydrogen.append(clean)
        elif not only_nh:
            others.append(clean)
    return neon + hydrogen + others


def _session_available_models(session: dict[str, Any]) -> list[dict[str, str]]:
    """Extract pure base models ``[{id, name}]`` from ``session/new`` ``configOptions``.

    Prefers ACP v1 ``configOptions`` (``id == "model"``), which lists base models
    separately from ``thought_level``. Falls back to deduplicating base IDs from
    legacy ``models.availableModels`` when ``configOptions`` is absent.
    """
    config_options = session.get("configOptions") or []
    model_opt = next(
        (o for o in config_options if isinstance(o, dict) and "model" in (o.get("category"), o.get("id"))),
        None,
    )
    if model_opt:
        out: list[dict[str, str]] = []
        seen: set[str] = set()
        for item in model_opt.get("options") or []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("value") or "").strip()
            if not mid or mid in seen:
                continue
            seen.add(mid)
            out.append({"id": mid, "name": str(item.get("name") or mid).strip()})
        if out:
            return out

    models_block = session.get("models")
    if isinstance(models_block, dict):
        avail = models_block.get("availableModels")
        if isinstance(avail, list) and avail:
            out = []
            seen = set()
            for item in avail:
                if not isinstance(item, dict):
                    continue
                raw_mid = str(item.get("modelId") or "").strip()
                if not raw_mid:
                    continue
                m = _EFFORT_SUFFIX_RE.match(raw_mid.lower())
                mid = m.group(1) if m else raw_mid
                if mid in seen:
                    continue
                seen.add(mid)
                name = str(item.get("name") or mid).strip()
                if m:
                    name = re.sub(r"\s*\((?:Low|Medium|High|XHigh|Extra)\)\s*$", "", name, flags=re.IGNORECASE)
                out.append({"id": mid, "name": name})
            if out:
                return out
    return [{"id": mid, "name": mid} for mid in FALLBACK_MODELS]


def _model_selection_requests(
    session: dict[str, Any],
    requested_model: str,
    explicit_effort: str | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Build ACP requests selecting base model and ``thought_level`` independently."""
    session_id = str(session.get("sessionId") or "").strip()
    if not session_id or not requested_model:
        return []

    base_model, effort = split_model_and_effort(requested_model, reasoning_effort=explicit_effort)
    config_options = session.get("configOptions") or []
    model_opt = next(
        (o for o in config_options if isinstance(o, dict) and "model" in (o.get("category"), o.get("id"))),
        None,
    )
    thought_opt = next(
        (o for o in config_options if isinstance(o, dict) and "thought_level" in (o.get("category"), o.get("id"))),
        None,
    )

    reqs: list[tuple[str, dict[str, Any]]] = []
    if model_opt:
        valid_models = {
            str(o.get("value") or "").strip()
            for o in (model_opt.get("options") or [])
            if isinstance(o, dict)
        }
        if not valid_models or base_model in valid_models:
            reqs.append(
                (
                    "session/set_config_option",
                    {"sessionId": session_id, "configId": str(model_opt.get("id") or "model"), "value": base_model},
                )
            )
    if thought_opt and effort:
        valid_efforts = {
            str(o.get("value") or "").strip()
            for o in (thought_opt.get("options") or [])
            if isinstance(o, dict)
        }
        if not valid_efforts or effort in valid_efforts:
            reqs.append(
                (
                    "session/set_config_option",
                    {
                        "sessionId": session_id,
                        "configId": str(thought_opt.get("id") or "thought_level"),
                        "value": effort,
                    },
                )
            )

    if reqs:
        return reqs

    # Legacy fallback when server does not advertise configOptions: map onto availableModels via session/set_model.
    legacy_avail = {
        str(item.get("modelId") or "").strip()
        for item in ((session.get("models") or {}).get("availableModels") or [])
        if isinstance(item, dict)
    }
    candidate = f"{base_model}-{effort}" if effort else base_model
    if legacy_avail:
        if candidate in legacy_avail:
            return [("session/set_model", {"sessionId": session_id, "modelId": candidate})]
        if base_model in legacy_avail:
            return [("session/set_model", {"sessionId": session_id, "modelId": base_model})]
        for fallback_effort in ("medium", "high", "low", "xhigh"):
            alt = f"{base_model}-{fallback_effort}"
            if alt in legacy_avail:
                return [("session/set_model", {"sessionId": session_id, "modelId": alt})]
        return []
    return [("session/set_model", {"sessionId": session_id, "modelId": candidate})]


def _render_tool_calls_history(tool_calls: Any) -> str:
    """Render OpenAI assistant ``tool_calls`` back into ``<tool_call>`` blocks for transcript fidelity."""
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    blocks: list[str] = []
    for idx, tc in enumerate(tool_calls, start=1):
        if isinstance(tc, dict):
            tc_id = tc.get("id") or f"call_{idx}"
            fn = tc.get("function") or {}
            fn_name = fn.get("name") if isinstance(fn, dict) else ""
            fn_args = fn.get("arguments", "{}") if isinstance(fn, dict) else "{}"
        else:
            tc_id = getattr(tc, "id", None) or f"call_{idx}"
            fn = getattr(tc, "function", None)
            fn_name = getattr(fn, "name", "") if fn is not None else ""
            fn_args = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        if not fn_name:
            continue
        if not isinstance(fn_args, str):
            fn_args = json.dumps(fn_args, ensure_ascii=False)
        payload = {
            "id": str(tc_id),
            "type": "function",
            "function": {"name": str(fn_name), "arguments": fn_args},
        }
        blocks.append(f"<tool_call>{json.dumps(payload, ensure_ascii=False)}</tool_call>")
    return "\n".join(blocks)


def _extract_content_and_images(content: Any) -> tuple[str, list[dict[str, Any]]]:
    """Extract text and ACP image blocks from an OpenAI message ``content`` field."""
    images: list[dict[str, Any]] = []
    if content is None:
        return "", images
    if isinstance(content, str):
        return content.strip(), images
    if isinstance(content, dict):
        if "text" in content:
            return str(content.get("text") or "").strip(), images
        if isinstance(content.get("content"), str):
            return content["content"].strip(), images
        return json.dumps(content, ensure_ascii=False), images
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    text_parts.append(item.strip())
                continue
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").strip().lower()
            if item_type in ("text", "input_text") or "text" in item:
                t = str(item.get("text") or "").strip()
                if t:
                    text_parts.append(t)
            elif item_type == "image_url":
                img_obj = item.get("image_url")
                url = img_obj.get("url", "") if isinstance(img_obj, dict) else str(img_obj or "")
                m = _DATA_URI_RE.match(url.strip())
                if m:
                    # Validate base64 cleanly before sending to ACP.
                    raw_b64 = m.group("data").strip()
                    with contextlib.suppress(Exception):
                        base64.b64decode(raw_b64, validate=False)
                        images.append({"type": "image", "mimeType": m.group("mime"), "data": raw_b64})
        return "\n".join(text_parts).strip(), images
    return str(content).strip(), images


def _reuse_sessions_enabled() -> bool:
    return os.getenv("HERMES_AGY_REUSE_SESSION", "1").strip().lower() not in ("0", "false", "no", "off")


def _fingerprint_value(value: Any) -> str:
    """Stable SHA-256 hex digest for a JSON-like structure."""
    import hashlib

    def _default(obj: Any) -> Any:
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "__dict__"):
            return vars(obj)
        return str(obj)

    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _message_fingerprints(messages: list[dict[str, Any]]) -> list[str]:
    fps: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            fps.append(_fingerprint_value(msg))
            continue
        role = str(msg.get("role") or "").strip().lower()
        key = {
            "role": role,
            "content": msg.get("content"),
            "name": msg.get("name"),
            "tool_call_id": msg.get("tool_call_id"),
            "tool_calls": msg.get("tool_calls"),
        }
        fps.append(_fingerprint_value(key))
    return fps


def _tools_fingerprint(tools: list[dict[str, Any]] | None, tool_choice: Any) -> str:
    return _fingerprint_value({"tools": tools or [], "tool_choice": tool_choice})


def _render_transcript_entries(messages: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    transcript: list[str] = []
    attached_images: list[dict[str, Any]] = []

    for message in (m for m in messages if isinstance(m, dict)):
        role = str(message.get("role") or "unknown").strip().lower()
        text, images = _extract_content_and_images(message.get("content"))
        if images:
            attached_images.extend(images)

        parts: list[str] = []
        if text:
            parts.append(text)

        if role == "assistant":
            tc_text = _render_tool_calls_history(message.get("tool_calls"))
            if tc_text:
                parts.append(tc_text)

        if not parts:
            continue

        label = _ROLE_LABELS.get(role, "Context")
        if role == "tool":
            meta: list[str] = []
            if name := str(message.get("name") or "").strip():
                meta.append(f"name={name}")
            if tc_id := str(message.get("tool_call_id") or "").strip():
                meta.append(f"tool_call_id={tc_id}")
            if meta:
                label = f"Tool ({', '.join(meta)})"

        transcript.append(f"{label}:\n" + "\n".join(parts))
    return transcript, attached_images


def format_messages_as_acp_prompt(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: Any = None,
) -> list[dict[str, Any]]:
    """Convert full OpenAI ``messages`` + ``tools`` into ACP ``prompt`` content blocks."""
    from agent.acp_openai_bridge import render_tool_bridge_sections as _render_tool_bridge_sections

    sections: list[str] = [*_PROMPT_PREAMBLE, *_render_tool_bridge_sections(tools, tool_choice)]
    transcript, attached_images = _render_transcript_entries(messages)

    if transcript:
        sections.append("Conversation transcript:\n\n" + "\n\n".join(transcript))
    sections.append("Continue the conversation from the latest user request.")

    prompt_text = "\n\n".join(s.strip() for s in sections if s and s.strip())
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    blocks.extend(attached_images)
    return blocks


def format_delta_messages_as_acp_prompt(delta_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert only newly appended messages for a reused ACP session (preserves prompt cache)."""
    # Drop a leading assistant message already generated by this ACP session on the previous turn.
    trimmed = list(delta_messages)
    if len(trimmed) > 1 and isinstance(trimmed[0], dict):
        if str(trimmed[0].get("role") or "").strip().lower() == "assistant":
            trimmed = trimmed[1:]

    transcript, attached_images = _render_transcript_entries(trimmed)
    prompt_text = "\n\n".join(transcript).strip() or "Continue."
    blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    blocks.extend(attached_images)
    return blocks


def _build_usage_namespace(raw_usage: Any) -> SimpleNamespace:
    if not isinstance(raw_usage, dict):
        return SimpleNamespace(
            prompt_tokens=0,
            completion_tokens=0,
            total_tokens=0,
            prompt_tokens_details=SimpleNamespace(cached_tokens=0),
            completion_tokens_details=SimpleNamespace(reasoning_tokens=0),
        )
    prompt_tokens = int(raw_usage.get("inputTokens") or 0)
    completion_tokens = int(raw_usage.get("outputTokens") or 0)
    total_tokens = int(raw_usage.get("totalTokens") or (prompt_tokens + completion_tokens))
    cached_tokens = int(raw_usage.get("cachedReadTokens") or 0)
    thought_tokens = int(raw_usage.get("thoughtTokens") or 0)
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=thought_tokens),
    )


class _StickySession:
    """Reusable ACP session tracked across turns to maximize backend prompt-cache hits."""

    def __init__(
        self,
        *,
        session_id: str,
        session_meta: dict[str, Any],
        event_queue: queue.Queue[Any],
        cwd: str,
        tools_fingerprint: str,
    ) -> None:
        self.session_id = session_id
        self.session_meta = session_meta
        self.event_queue = event_queue
        self.cwd = cwd
        self.tools_fingerprint = tools_fingerprint
        self.sent_fingerprints: list[str] = []
        self.last_model: str | None = None
        self.last_effort: str | None = None
        self.last_used = time.monotonic()
        self.in_use = True


class PersistentAgyACPProcess:
    """Manages one persistent ``agy acp --stdio`` child process with JSON-RPC multiplexing."""

    def __init__(self, command: str, args: list[str], cwd: str) -> None:
        self.command = command
        self.args = list(args)
        self.cwd = cwd

        self._lifecycle_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._sessions_lock = threading.Lock()

        self._proc: subprocess.Popen[str] | None = None
        self._initialized = False
        self._init_result: dict[str, Any] = {}
        self._stderr_tail: deque[str] = deque(maxlen=60)
        self._next_id = 0
        self._pending: dict[int, queue.Queue[Any]] = {}
        self._session_queues: dict[str, queue.Queue[Any]] = {}
        self._sticky_sessions: dict[str, _StickySession] = {}
        self._cached_models: list[dict[str, str]] | None = None
        self._cached_models_at: float = 0.0

    @property
    def pid(self) -> int | None:
        proc = self._proc
        return proc.pid if proc is not None and proc.poll() is None else None

    def is_alive(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None and self._initialized

    def ensure_started(self, *, timeout_seconds: float = _DEFAULT_INIT_TIMEOUT_SECONDS) -> dict[str, Any]:
        with self._lifecycle_lock:
            if self.is_alive():
                return self._init_result
            self._stop_locked()
            self._spawn_locked()
            try:
                result = self._send_request_raw(
                    "initialize",
                    _INITIALIZE_PARAMS,
                    timeout_seconds=min(timeout_seconds, _DEFAULT_INIT_TIMEOUT_SECONDS),
                )
            except Exception:
                self._stop_locked()
                raise
            self._init_result = result if isinstance(result, dict) else {}
            self._initialized = True
            logger.debug("Started persistent agy ACP subprocess (pid=%s)", self.pid)
            return self._init_result

    def _spawn_locked(self) -> None:
        self._stderr_tail.clear()
        try:
            proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=self.cwd,
                env=_build_subprocess_env(),
                creationflags=_windows_creation_flags(),
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"Could not start Google Antigravity ACP command '{self.command}'. "
                "Install `agy` CLI or set HERMES_AGY_ACP_COMMAND / AGY_CLI_PATH."
            ) from exc

        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            raise RuntimeError("agy ACP subprocess did not expose stdin/stdout pipes.")

        self._proc = proc
        self._initialized = False

        threading.Thread(target=self._stdout_reader, args=(proc,), daemon=True, name=f"agy-acp-stdout-{proc.pid}").start()
        threading.Thread(target=self._stderr_reader, args=(proc,), daemon=True, name=f"agy-acp-stderr-{proc.pid}").start()

    def _stderr_reader(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        try:
            for line in stream:
                self._stderr_tail.append(line.rstrip("\r\n"))
        except Exception:
            pass

    def _stdout_reader(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        try:
            if stream is not None:
                for line in stream:
                    text = line.strip()
                    if not text:
                        continue
                    try:
                        msg = json.loads(text)
                    except Exception:
                        continue
                    if isinstance(msg, dict):
                        self._dispatch_message(proc, msg)
        except Exception as exc:
            logger.debug("agy ACP stdout reader stopped: %s", exc)
        finally:
            self._notify_eof(proc)

    def _notify_eof(self, proc: subprocess.Popen[str]) -> None:
        with self._pending_lock:
            pending_queues = list(self._pending.values())
            self._pending.clear()
        for q in pending_queues:
            q.put(_EOF_SENTINEL)

        with self._sessions_lock:
            session_queues = list(self._session_queues.values())
            self._sticky_sessions.clear()
        for q in session_queues:
            q.put(_EOF_SENTINEL)

        with self._lifecycle_lock:
            if self._proc is proc:
                self._initialized = False

    def _dispatch_message(self, proc: subprocess.Popen[str], msg: dict[str, Any]) -> None:
        method = msg.get("method")
        msg_id = msg.get("id")

        # 1. Server -> Client notification or request
        if isinstance(method, str):
            if method == "session/update":
                params = msg.get("params") or {}
                sid = str(params.get("sessionId") or "").strip()
                if sid:
                    with self._sessions_lock:
                        sq = self._session_queues.get(sid)
                    if sq is not None:
                        sq.put(msg)
                return

            # Server -> Client RPC request (has id): always respond so server never hangs.
            if msg_id is not None:
                self._handle_server_request(proc, msg_id, method, msg.get("params") or {})
            return

        # 2. Response to one of our JSON-RPC requests
        if msg_id is not None:
            with self._pending_lock:
                q = self._pending.pop(msg_id, None)
            if q is not None:
                q.put(msg)

    def _handle_server_request(
        self,
        proc: subprocess.Popen[str],
        message_id: Any,
        method: str,
        params: dict[str, Any],
    ) -> None:
        if method == "session/request_permission":
            # Never allow AGY's own built-in tools to execute side effects; Hermes owns tools.
            response = {"jsonrpc": "2.0", "id": message_id, "result": {"outcome": {"outcome": "cancelled"}}}
        else:
            response = {
                "jsonrpc": "2.0",
                "id": message_id,
                "error": {"code": -32601, "message": f"ACP client method '{method}' is disabled in Hermes AGY provider."},
            }
        self._write_json(proc, response)

    def _write_json(self, proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False) + "\n"
        with self._write_lock:
            if proc.stdin is None or proc.poll() is not None:
                raise RuntimeError(self._format_exit_error(proc))
            try:
                proc.stdin.write(line)
                proc.stdin.flush()
            except OSError as exc:
                raise RuntimeError(f"Failed writing to agy ACP stdin: {exc}") from exc

    def _format_exit_error(self, proc: subprocess.Popen[str] | None) -> str:
        stderr_text = "\n".join(self._stderr_tail).strip()
        code = proc.returncode if proc is not None else None
        if stderr_text:
            return f"agy ACP subprocess exited unexpectedly (code={code}): {stderr_text}"
        return f"agy ACP subprocess exited unexpectedly (code={code})."

    def _send_request_raw(
        self,
        method: str,
        params: dict[str, Any],
        *,
        timeout_seconds: float,
    ) -> Any:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise RuntimeError(self._format_exit_error(proc))

        resp_queue: queue.Queue[Any] = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._next_id += 1
            req_id = self._next_id
            self._pending[req_id] = resp_queue

        try:
            self._write_json(proc, {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            try:
                msg = resp_queue.get(timeout=timeout_seconds)
            except queue.Empty as exc:
                raise TimeoutError(f"Timed out waiting for agy ACP response to '{method}'.") from exc
        finally:
            with self._pending_lock:
                self._pending.pop(req_id, None)

        if msg is _EOF_SENTINEL:
            raise RuntimeError(self._format_exit_error(proc))
        if "error" in msg:
            err = msg.get("error") or {}
            raise RuntimeError(f"agy ACP {method} failed: {err.get('message') or err}")
        return msg.get("result")

    def request(self, method: str, params: dict[str, Any], *, timeout_seconds: float) -> Any:
        self.ensure_started(timeout_seconds=timeout_seconds)
        return self._send_request_raw(method, params, timeout_seconds=timeout_seconds)

    def _create_raw_session(self, *, cwd: str | None = None, timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS) -> tuple[dict[str, Any], str, queue.Queue[Any]]:
        self.ensure_started(timeout_seconds=timeout_seconds)
        session_cwd = cwd or self.cwd
        try:
            session = self._send_request_raw(
                "session/new",
                {"cwd": session_cwd, "mcpServers": []},
                timeout_seconds=min(timeout_seconds, 60.0),
            )
        except RuntimeError:
            with self._lifecycle_lock:
                self._stop_locked()
            self.ensure_started(timeout_seconds=timeout_seconds)
            session = self._send_request_raw(
                "session/new",
                {"cwd": session_cwd, "mcpServers": []},
                timeout_seconds=min(timeout_seconds, 60.0),
            )

        if not isinstance(session, dict) or not str(session.get("sessionId") or "").strip():
            raise RuntimeError("agy ACP session/new did not return a valid sessionId.")

        session_id = str(session["sessionId"]).strip()
        event_queue: queue.Queue[Any] = queue.Queue()
        with self._sessions_lock:
            self._session_queues[session_id] = event_queue

        models = _session_available_models(session)
        if models:
            self._cached_models = models
            self._cached_models_at = time.monotonic()
        return session, session_id, event_queue

    def _close_session_id(self, session_id: str) -> None:
        with self._sessions_lock:
            self._session_queues.pop(session_id, None)
            self._sticky_sessions.pop(session_id, None)
        if self.is_alive():
            with contextlib.suppress(Exception):
                self._send_request_raw(
                    "session/close",
                    {"sessionId": session_id},
                    timeout_seconds=_DEFAULT_CLOSE_TIMEOUT_SECONDS,
                )

    def _evict_idle_sticky_sessions(self, *, max_keep: int = _MAX_STICKY_SESSIONS) -> None:
        now = time.monotonic()
        to_close: list[str] = []
        with self._sessions_lock:
            idle = [s for s in self._sticky_sessions.values() if not s.in_use]
            for s in idle:
                if (now - s.last_used) > _STICKY_SESSION_IDLE_TTL_SECONDS:
                    to_close.append(s.session_id)
            remaining_idle = [s for s in idle if s.session_id not in to_close]
            active_count = sum(1 for s in self._sticky_sessions.values() if s.in_use)
            overflow = (active_count + len(remaining_idle)) - max_keep
            if overflow > 0:
                remaining_idle.sort(key=lambda s: s.last_used)
                for s in remaining_idle[:overflow]:
                    to_close.append(s.session_id)
            for sid in to_close:
                self._sticky_sessions.pop(sid, None)
        for sid in to_close:
            self._close_session_id(sid)

    @contextlib.contextmanager
    def acquire_sticky_session(
        self,
        *,
        cwd: str | None = None,
        msg_fingerprints: list[str],
        tools_fingerprint: str,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
        reuse: bool = True,
    ) -> Iterator[tuple[_StickySession, int]]:
        """Acquire a reusable ACP session matching *msg_fingerprints*' prefix, or open a new one.

        Yields ``(sticky_session, matched_prefix_len)``. When ``matched_prefix_len > 0``,
        only ``messages[matched_prefix_len:]`` need to be sent so backend prompt cache hits.
        On exception, the session is discarded and closed rather than returned to the pool.
        """
        session_cwd = cwd or self.cwd
        matched_session: _StickySession | None = None
        matched_prefix = 0

        if reuse and self.is_alive() and msg_fingerprints:
            self._evict_idle_sticky_sessions()
            with self._sessions_lock:
                # Pick the idle session with the longest matching prefix.
                best: _StickySession | None = None
                best_len = 0
                for s in self._sticky_sessions.values():
                    if s.in_use or s.cwd != session_cwd or s.tools_fingerprint != tools_fingerprint:
                        continue
                    prev_len = len(s.sent_fingerprints)
                    if 0 < prev_len < len(msg_fingerprints) and msg_fingerprints[:prev_len] == s.sent_fingerprints:
                        if prev_len > best_len:
                            best = s
                            best_len = prev_len
                if best is not None:
                    best.in_use = True
                    best.last_used = time.monotonic()
                    matched_session = best
                    matched_prefix = best_len

        if matched_session is not None:
            # Drain any leftover notifications from the previous turn.
            while True:
                try:
                    matched_session.event_queue.get_nowait()
                except queue.Empty:
                    break
            sticky = matched_session
        else:
            self._evict_idle_sticky_sessions(max_keep=max(0, _MAX_STICKY_SESSIONS - 1))
            session_meta, session_id, event_queue = self._create_raw_session(
                cwd=session_cwd, timeout_seconds=timeout_seconds
            )
            sticky = _StickySession(
                session_id=session_id,
                session_meta=session_meta,
                event_queue=event_queue,
                cwd=session_cwd,
                tools_fingerprint=tools_fingerprint,
            )
            if reuse:
                with self._sessions_lock:
                    self._sticky_sessions[session_id] = sticky

        succeeded = False
        try:
            yield sticky, matched_prefix
            succeeded = True
        finally:
            if succeeded and reuse and self.is_alive():
                with self._sessions_lock:
                    sticky.sent_fingerprints = list(msg_fingerprints)
                    sticky.last_used = time.monotonic()
                    sticky.in_use = False
            else:
                self._close_session_id(sticky.session_id)

    @contextlib.contextmanager
    def open_session(
        self,
        *,
        cwd: str | None = None,
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    ) -> Iterator[tuple[dict[str, Any], queue.Queue[Any]]]:
        """Open a one-shot session on the persistent ``agy acp`` process and close it on exit."""
        session, session_id, event_queue = self._create_raw_session(cwd=cwd, timeout_seconds=timeout_seconds)
        try:
            yield session, event_queue
        finally:
            self._close_session_id(session_id)

    def list_models_detailed(self, *, timeout_seconds: float = 20.0, force_refresh: bool = False) -> list[dict[str, str]]:
        if not force_refresh and self._cached_models and (time.monotonic() - self._cached_models_at) < 300.0:
            return list(self._cached_models)
        with self.open_session(timeout_seconds=timeout_seconds) as (session, _):
            return _session_available_models(session)

    def _stop_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._initialized = False
        with self._sessions_lock:
            self._sticky_sessions.clear()
            self._session_queues.clear()
        if proc is None:
            return
        with contextlib.suppress(Exception):
            if proc.stdin is not None:
                proc.stdin.close()
        try:
            proc.terminate()
            proc.wait(timeout=2.0)
        except Exception:
            with contextlib.suppress(Exception):
                proc.kill()
        for stream in (proc.stdout, proc.stderr):
            with contextlib.suppress(Exception):
                if stream is not None:
                    stream.close()

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stop_locked()


def get_persistent_process(command: str, args: list[str], cwd: str) -> PersistentAgyACPProcess:
    key = (command, tuple(args), cwd)
    with _PROCESS_POOL_LOCK:
        proc = _PROCESS_POOL.get(key)
        if proc is None:
            proc = PersistentAgyACPProcess(command, args, cwd)
            _PROCESS_POOL[key] = proc
        return proc


def shutdown_all_processes() -> None:
    with _PROCESS_POOL_LOCK:
        procs = list(_PROCESS_POOL.values())
        _PROCESS_POOL.clear()
    for proc in procs:
        with contextlib.suppress(Exception):
            proc.stop()


atexit.register(shutdown_all_processes)


class AgyACPClient:
    """OpenAI-client-compatible facade backed by a persistent ``agy acp`` subprocess."""

    # Tell Hermes auxiliary/runtime wrappers this client owns its own non-HTTP transport.
    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        default_headers: dict[str, str] | None = None,
        acp_command: str | None = None,
        acp_args: list[str] | None = None,
        acp_cwd: str | None = None,
        command: str | None = None,
        args: list[str] | None = None,
        persistent: bool = True,
        **_: Any,
    ) -> None:
        self.api_key = api_key or PROVIDER_NAME
        self.base_url = base_url or ACP_MARKER_BASE_URL
        self._default_headers = dict(default_headers or {})
        self._acp_command = acp_command or command or resolve_agy_command()
        self._acp_args = list(acp_args or args or resolve_agy_args())
        self._acp_cwd = _resolve_cwd(acp_cwd)
        self._persistent = persistent
        self._process = (
            get_persistent_process(self._acp_command, self._acp_args, self._acp_cwd)
            if persistent
            else PersistentAgyACPProcess(self._acp_command, self._acp_args, self._acp_cwd)
        )
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create_chat_completion))
        self.is_closed = False
        self.last_session_id: str | None = None

    @property
    def subprocess_pid(self) -> int | None:
        return self._process.pid

    def __enter__(self) -> "AgyACPClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def close(self) -> None:
        # Persistent pool processes are intentionally kept alive across client instances
        # and torn down cleanly via atexit / shutdown_all_processes().
        if not self._persistent:
            self._process.stop()
            self.is_closed = True

    def list_models(self, *, timeout_seconds: float = 20.0, force_refresh: bool = False) -> list[str]:
        detailed = self._process.list_models_detailed(timeout_seconds=timeout_seconds, force_refresh=force_refresh)
        return _prioritize_models([m["id"] for m in detailed])

    def list_models_detailed(self, *, timeout_seconds: float = 20.0, force_refresh: bool = False) -> list[dict[str, str]]:
        detailed = self._process.list_models_detailed(timeout_seconds=timeout_seconds, force_refresh=force_refresh)
        by_id = {m["id"]: m for m in detailed}
        ordered_ids = _prioritize_models(list(by_id.keys()))
        return [by_id[mid] for mid in ordered_ids]

    def _create_chat_completion(
        self,
        *,
        model: str | None = None,
        messages: list[dict[str, Any]] | None = None,
        timeout: Any = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: Any = None,
        stream: bool = False,
        **kwargs: Any,
    ) -> Any:
        explicit_effort = _extract_reasoning_effort(kwargs)
        resolved_model, resolved_effort = split_model_and_effort(model, reasoning_effort=explicit_effort)
        timeout_seconds = _effective_timeout(timeout)
        msg_list = list(messages or [])

        # True incremental streaming when no tool definitions are present.
        # When tools are provided, buffer so `<tool_call>` blocks are cleanly stripped
        # and converted into structured OpenAI tool_calls before emission.
        if stream and not tools:
            return self._stream_prompt(
                msg_list,
                tools=tools,
                tool_choice=tool_choice,
                model=resolved_model,
                explicit_effort=resolved_effort,
                timeout_seconds=timeout_seconds,
            )

        from agent.acp_openai_bridge import (
            completion_to_stream_chunks as _completion_to_stream_chunks,
            extract_tool_calls_from_text as _extract_tool_calls_from_text,
        )

        text, reasoning, usage = self._run_prompt_blocking(
            msg_list,
            tools=tools,
            tool_choice=tool_choice,
            model=resolved_model,
            explicit_effort=resolved_effort,
            timeout_seconds=timeout_seconds,
        )
        tool_calls, cleaned_text = _extract_tool_calls_from_text(text)
        message = SimpleNamespace(
            content=cleaned_text,
            tool_calls=tool_calls,
            reasoning=reasoning or None,
            reasoning_content=reasoning or None,
            reasoning_details=None,
        )
        completion = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
            usage=usage,
            model=resolved_model,
        )
        return _completion_to_stream_chunks(completion) if stream else completion

    def _apply_model(
        self,
        sticky: _StickySession,
        model: str,
        explicit_effort: str | None,
        timeout_seconds: float,
    ) -> None:
        if sticky.last_model == model and sticky.last_effort == explicit_effort:
            return
        for method, params in _model_selection_requests(sticky.session_meta, model, explicit_effort):
            # Skip redundant config updates when only one of model / thought_level changed.
            if method == "session/set_config_option":
                cid = params.get("configId")
                val = params.get("value")
                if cid == "model" and sticky.last_model == val:
                    continue
                if cid == "thought_level" and sticky.last_effort == val:
                    continue
            try:
                self._process.request(method, params, timeout_seconds=min(timeout_seconds, 15.0))
            except Exception as exc:
                logger.warning("agy ACP %s(%s) failed; continuing with session default: %s", method, params, exc)
        sticky.last_model = model
        sticky.last_effort = explicit_effort

    @staticmethod
    def _build_prompt_for_session(
        messages: list[dict[str, Any]],
        *,
        matched_prefix: int,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
    ) -> list[dict[str, Any]]:
        if matched_prefix > 0:
            return format_delta_messages_as_acp_prompt(messages[matched_prefix:])
        return format_messages_as_acp_prompt(messages, tools=tools, tool_choice=tool_choice)

    def _run_prompt_blocking(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        model: str,
        explicit_effort: str | None,
        timeout_seconds: float,
    ) -> tuple[str, str, SimpleNamespace]:
        deadline = time.monotonic() + timeout_seconds
        msg_fps = _message_fingerprints(messages)
        tools_fp = _tools_fingerprint(tools, tool_choice)
        with self._process.acquire_sticky_session(
            cwd=self._acp_cwd,
            msg_fingerprints=msg_fps,
            tools_fingerprint=tools_fp,
            timeout_seconds=timeout_seconds,
            reuse=_reuse_sessions_enabled(),
        ) as (sticky, matched_prefix):
            session_id = sticky.session_id
            event_queue = sticky.event_queue
            self.last_session_id = session_id
            self._apply_model(sticky, model, explicit_effort, max(1.0, deadline - time.monotonic()))
            prompt_blocks = self._build_prompt_for_session(
                messages, matched_prefix=matched_prefix, tools=tools, tool_choice=tool_choice
            )

            result_holder: dict[str, Any] = {}
            error_holder: list[BaseException] = []
            done_event = threading.Event()

            def _do_prompt() -> None:
                try:
                    remaining = max(1.0, deadline - time.monotonic())
                    res = self._process.request(
                        "session/prompt",
                        {"sessionId": session_id, "prompt": prompt_blocks},
                        timeout_seconds=remaining,
                    )
                    if isinstance(res, dict):
                        result_holder.update(res)
                except BaseException as exc:
                    error_holder.append(exc)
                finally:
                    done_event.set()

            worker = threading.Thread(target=_do_prompt, daemon=True)
            worker.start()

            text_parts: list[str] = []
            reasoning_parts: list[str] = []

            while not done_event.is_set() or not event_queue.empty():
                try:
                    msg = event_queue.get(timeout=0.05)
                except queue.Empty:
                    if time.monotonic() >= deadline and not done_event.is_set():
                        raise TimeoutError(f"Timed out waiting for agy ACP prompt completion ({model}).")
                    continue
                if msg is _EOF_SENTINEL:
                    break
                self._collect_update(msg, text_parts, reasoning_parts)

            worker.join(timeout=1.0)
            if error_holder:
                raise error_holder[0]

            usage = _build_usage_namespace(result_holder.get("usage"))
            return "".join(text_parts), "".join(reasoning_parts), usage

    def _stream_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None,
        tool_choice: Any,
        model: str,
        explicit_effort: str | None,
        timeout_seconds: float,
    ) -> Iterator[SimpleNamespace]:
        """Yield OpenAI-shaped stream chunks incrementally as ``session/update`` events arrive."""
        deadline = time.monotonic() + timeout_seconds
        msg_fps = _message_fingerprints(messages)
        tools_fp = _tools_fingerprint(tools, tool_choice)
        with self._process.acquire_sticky_session(
            cwd=self._acp_cwd,
            msg_fingerprints=msg_fps,
            tools_fingerprint=tools_fp,
            timeout_seconds=timeout_seconds,
            reuse=_reuse_sessions_enabled(),
        ) as (sticky, matched_prefix):
            session_id = sticky.session_id
            event_queue = sticky.event_queue
            self.last_session_id = session_id
            self._apply_model(sticky, model, explicit_effort, max(1.0, deadline - time.monotonic()))
            prompt_blocks = self._build_prompt_for_session(
                messages, matched_prefix=matched_prefix, tools=tools, tool_choice=tool_choice
            )

            result_holder: dict[str, Any] = {}
            error_holder: list[BaseException] = []
            done_event = threading.Event()

            def _do_prompt() -> None:
                try:
                    remaining = max(1.0, deadline - time.monotonic())
                    res = self._process.request(
                        "session/prompt",
                        {"sessionId": session_id, "prompt": prompt_blocks},
                        timeout_seconds=remaining,
                    )
                    if isinstance(res, dict):
                        result_holder.update(res)
                except BaseException as exc:
                    error_holder.append(exc)
                finally:
                    done_event.set()

            worker = threading.Thread(target=_do_prompt, daemon=True)
            worker.start()

            sent_role = False
            while not done_event.is_set() or not event_queue.empty():
                try:
                    msg = event_queue.get(timeout=0.05)
                except queue.Empty:
                    if time.monotonic() >= deadline and not done_event.is_set():
                        raise TimeoutError(f"Timed out waiting for agy ACP stream completion ({model}).")
                    continue
                if msg is _EOF_SENTINEL:
                    break

                update = (msg.get("params") or {}).get("update") or {}
                kind = str(update.get("sessionUpdate") or "").strip()
                content = update.get("content") or {}
                chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
                if not chunk_text:
                    continue

                if kind == "agent_message_chunk":
                    delta = SimpleNamespace(
                        role="assistant" if not sent_role else None,
                        content=chunk_text,
                        tool_calls=None,
                        reasoning=None,
                        reasoning_content=None,
                    )
                    sent_role = True
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)],
                        model=model,
                        usage=None,
                    )
                elif kind == "agent_thought_chunk":
                    delta = SimpleNamespace(
                        role="assistant" if not sent_role else None,
                        content=None,
                        tool_calls=None,
                        reasoning=chunk_text,
                        reasoning_content=chunk_text,
                    )
                    sent_role = True
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)],
                        model=model,
                        usage=None,
                    )

            worker.join(timeout=1.0)
            if error_holder:
                raise error_holder[0]

            # Final finish_reason chunk + usage chunk
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        index=0,
                        delta=SimpleNamespace(
                            role=None, content=None, tool_calls=None, reasoning=None, reasoning_content=None
                        ),
                        finish_reason="stop",
                    )
                ],
                model=model,
                usage=None,
            )
            yield SimpleNamespace(
                choices=[],
                model=model,
                usage=_build_usage_namespace(result_holder.get("usage")),
            )

    @staticmethod
    def _collect_update(msg: dict[str, Any], text_parts: list[str], reasoning_parts: list[str]) -> None:
        update = (msg.get("params") or {}).get("update") or {}
        content = update.get("content") or {}
        chunk_text = str(content.get("text") or "") if isinstance(content, dict) else ""
        if not chunk_text:
            return
        kind = str(update.get("sessionUpdate") or "").strip()
        if kind == "agent_message_chunk":
            text_parts.append(chunk_text)
        elif kind == "agent_thought_chunk":
            reasoning_parts.append(chunk_text)
