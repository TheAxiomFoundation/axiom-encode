"""Helpers for running the Codex CLI used by Axiom Encode."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
from pathlib import Path

DEFAULT_CODEX_REASONING_EFFORT = "low"
# Allow two 45-second shutdown waits (see issue #2527), plus 5 seconds to exit.
CODEX_SHUTDOWN_GRACE_SECONDS = 95

# `encode` exits with this status when the provider refuses the Codex login, so
# a caller can stop using that login. It is EX_NOPERM in sysexits.h.
CODEX_LOGIN_REFUSED_EXIT_CODE = 77
CODEX_LOGIN_REFUSED_NOTICE = (
    "Codex login refused: the provider did not accept this Codex login. "
    "Sign in to Codex again before the next encode."
)
# How Codex reports a login its provider will not refresh: the
# REFRESH_TOKEN_*_MESSAGE constants in codex-rs/login/src/auth/manager.rs
# (Codex 0.177.3). It reports a refresh that may still work in other words.
_REFUSED_REFRESH_MESSAGES = tuple(
    f"Your access token could not be refreshed{reason}"
    for reason in (
        " because your refresh token has expired.",
        " because your refresh token was already used.",
        " because your refresh token was revoked.",
        " because you have since logged out or signed in to another account.",
        ". Please log out and sign in again.",
    )
)
# Codex reports a 401 on a model request that outlived its own token refresh as
# "unexpected status 401 Unauthorized: <reason>, url: <url>, ...".
# For a ChatGPT login it looks up workspace routing first, and a 401 there ends
# as "workspace routing discovery unauthorized (401)". That text covers a login
# the provider still refuses after a good refresh, and also a refresh that
# failed for a passing reason. It proves neither, so it does not count.
_UNAUTHORIZED = re.compile(
    r"unexpected status 401 Unauthorized(?:: (?P<reason>.*?))?(?:, url: .*)?",
    re.DOTALL,
)
# The words of a body that says no more than the status. Codex writes "Unknown
# error" for an empty one.
_NO_REASON = ("", "unknown error", "unauthorized", "detail unauthorized")
# Both also match inside codes such as "token_expired" and "model_not_found".
_LOGIN_REASON = re.compile(
    r"(?<![a-z])(?:authentication|credentials?|bearer|tokens?|api[ _]key"
    r"|(?:sign|log|signing|logging) in)(?![a-z])",
    re.IGNORECASE,
)
# The provider can answer 401 to a login it accepts.
_OTHER_REASON = re.compile(
    r"(?<![a-z])(?:models?|limit(?:s|ed)?|quota|usage|plans?|billing"
    r"|permissions?|scopes?)(?![a-z])",
    re.IGNORECASE,
)

# What Codex says about a stream that stayed silent for the provider's
# ``stream_idle_timeout_ms``: codex-rs/codex-api/src/endpoint/responses_websocket.rs
# and codex-rs/codex-api/src/sse/responses.rs, Codex 0.177.3.
_IDLE_STREAM = (
    r"stream disconnected before completion: idle timeout waiting for (?:websocket|SSE)"
)
_IDLE_STREAM_ERROR = re.compile(
    rf"{_IDLE_STREAM}|Reconnecting\.\.\. [0-9]+/[0-9]+ \({_IDLE_STREAM}\)"
)
# Codex prints this one as an item, before it goes on over HTTPS.
_IDLE_STREAM_WARNING = re.compile(
    rf"Falling back from WebSockets to HTTPS transport\. {_IDLE_STREAM}"
)


def stop_codex_process(process: subprocess.Popen[str]) -> bool:
    """Interrupt and reap Codex, reporting a fallback that ended in SIGKILL."""
    if process.poll() is not None:
        return False

    process.send_signal(signal.SIGINT)
    try:
        process.wait(timeout=CODEX_SHUTDOWN_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        return process.wait() == -signal.SIGKILL
    return False


def validate_codex_reasoning_effort(effort: str) -> str:
    """Validate Codex's extensible, nonempty reasoning-effort string."""
    if not isinstance(effort, str) or not effort or effort != effort.strip():
        raise ValueError(
            "Codex reasoning effort must be a nonempty string without surrounding whitespace"
        )
    return effort


def resolve_codex_cli() -> str:
    """Return the Codex executable, preferring the Desktop-bundled CLI."""
    # The trusted supervisor supplies the exact hash-verified executable. Never
    # rediscover it through PATH, an override, or the Desktop app.
    if os.getenv("AXIOM_ENCODE_TRUSTED_RUNTIME") == "1" and os.getenv("CODEX_HOME"):
        executable = os.getenv("AXIOM_ENCODE_TRUSTED_CODEX_BIN")
        if not executable or not Path(executable).is_absolute():
            raise RuntimeError("Trusted runtime did not bind an absolute Codex CLI")
        return executable

    override = os.getenv("AXIOM_ENCODE_CODEX_BIN")
    if override:
        return override

    app_binary = Path("/Applications/Codex.app/Contents/Resources/codex")
    if app_binary.exists():
        return str(app_binary)

    return shutil.which("codex") or "codex"


_CHATGPT_ACCOUNT_MODEL_REJECTION = (
    "not supported when using Codex with a ChatGPT account"
)


def with_codex_model_availability_hint(error: str | None) -> str | None:
    """Suggest account-specific checks only when Codex actually rejects a model.

    ChatGPT-account Codex answers an unserved model with HTTP 400 "The '<model>'
    model is not supported when using Codex with a ChatGPT account". That is not
    a validator rejection, so encode escalation never retries it. Keyed on the
    returned text rather than a model family or auth mode, so successful GPT-6
    calls receive no availability warning.
    """
    if not error or _CHATGPT_ACCOUNT_MODEL_REJECTION not in error:
        return error
    return (
        f"{error}\nThe signed-in Codex account rejected the requested model. "
        "Update the Codex CLI and check the models available to that account. "
        "Select an available model with `encode --model MODEL "
        "--escalation-model MODEL`, `eval --runner claude:opus "
        "--runner codex:MODEL`, or AXIOM_ENCODE_REVIEWER_CODEX_MODEL=MODEL "
        "for the Codex reviewer."
    )


def _message_refuses_login(message: object) -> bool:
    """Return whether one Codex failure message says the login was refused.

    A 401 on a model request counts when it gives no reason or names the
    credential. One that names a model, a limit, a plan or a permission, or
    anything else, does not. Nor does a 401 from the workspace routing lookup.
    """
    if not isinstance(message, str):
        return False
    if message.startswith(_REFUSED_REFRESH_MESSAGES):
        return True
    unauthorized = _UNAUTHORIZED.fullmatch(message)
    if unauthorized is None:
        return False
    reason = unauthorized["reason"] or ""
    if " ".join(re.findall(r"\w+", reason)).lower() in _NO_REASON:
        return True
    return bool(_LOGIN_REASON.search(reason)) and not _OTHER_REASON.search(reason)


def codex_reports_refused_login(stdout: str) -> bool:
    """Return whether Codex's own events say the provider refused its login.

    ``stdout`` is the event stream of `codex exec --json`. Only its `error` and
    `turn.failed` events are read, never an answer, a command's output or the
    log on stderr, which can all quote the same words. An `error` event is not
    always the end: Codex can reconnect. So its last word on the turn decides,
    and a turn that went on or completed was not refused.
    """
    refused = False
    for line in stdout.split("\n"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind = event.get("type")
        if kind == "turn.completed":
            return False
        if kind == "error":
            refused = _message_refuses_login(event.get("message"))
        elif kind == "turn.failed":
            failure = event.get("error")
            message = failure.get("message") if isinstance(failure, dict) else None
            if message:
                refused = _message_refuses_login(message)
        elif isinstance(kind, str) and kind.startswith("item."):
            refused = False
    return refused


def codex_reports_idle_stream(stdout: str) -> bool:
    """Return whether Codex's last word on the turn is that its stream stayed silent.

    ``stdout`` is the event stream of `codex exec --json`, read as in
    ``codex_reports_refused_login``: only Codex's own failure events and its warning
    before the change to HTTPS count, and a turn that went on afterwards has none.
    """
    idle = False
    for line in stdout.split("\n"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        kind, form = event.get("type"), _IDLE_STREAM_ERROR
        if kind == "turn.completed":
            return False
        if kind == "error":
            message = event.get("message")
        elif kind == "turn.failed":
            failure = event.get("error")
            message = failure.get("message") if isinstance(failure, dict) else None
            if not message:
                continue
        elif isinstance(kind, str) and kind.startswith("item."):
            item, message = event.get("item"), None
            if (
                kind == "item.completed"
                and isinstance(item, dict)
                and item.get("type") == "error"
            ):
                message, form = item.get("message"), _IDLE_STREAM_WARNING
        else:
            continue
        idle = isinstance(message, str) and form.fullmatch(message) is not None
    return idle


def codex_auth_json_path() -> Path:
    """Return the Codex CLI auth file, honoring the CODEX_HOME override."""
    override = os.getenv("CODEX_HOME")
    home = Path(override) if override else Path.home() / ".codex"
    return home / "auth.json"


def codex_auth_error() -> str | None:
    """Return a clear error when the Codex CLI has no usable auth file.

    ``axiom-encode encode`` defaults to the Codex backend (gpt-6-luna), which
    authenticates through the Codex CLI's ``auth.json`` (ChatGPT sign-in or
    an ``OPENAI_API_KEY`` recorded by ``codex login``). When neither that
    file nor ``OPENAI_API_KEY`` is present, encoding fails deep inside the
    subprocess with an opaque message; surface an actionable one instead.
    Returns ``None`` when auth is available.
    """
    if os.getenv("OPENAI_API_KEY"):
        return None
    auth_path = codex_auth_json_path()
    if auth_path.is_file():
        return None
    return (
        f"Codex backend requires authentication but {auth_path} was not found. "
        "Run `codex login` (ChatGPT sign-in) to create it, set OPENAI_API_KEY, "
        "or pass an explicit backend such as `--backend claude`."
    )


# Short values (``null``-like flags, auth modes) are not credentials, and
# replacing them would mangle ordinary text. Tokens and keys are far longer.
_MIN_REDACTED_SECRET_LENGTH = 16
CODEX_AUTH_REDACTION = "[redacted-codex-auth]"


def codex_auth_secrets(codex_home: Path | str | None) -> frozenset[str]:
    """Return every long string value in ``<codex_home>/auth.json``.

    ``auth.json`` holds the subscription's ID, access and refresh tokens, or a
    recorded API key. The file's layout is the Codex CLI's, so every string
    leaf long enough to be a credential is collected rather than named keys.
    A missing or unreadable file yields nothing; this never raises.
    """
    if not codex_home:
        return frozenset()
    try:
        payload = json.loads((Path(codex_home) / "auth.json").read_text())
    except (OSError, ValueError, RecursionError):
        return frozenset()
    secrets: set[str] = set()
    pending: list[object] = [payload]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str) and len(value) >= _MIN_REDACTED_SECRET_LENGTH:
            secrets.add(value)
    return frozenset(secrets)


def redact_codex_auth_secrets(text: str, secrets: frozenset[str]) -> str:
    """Replace each secret, verbatim and JSON-escaped, before text is kept.

    Codex's ``--json`` event stream carries model output inside JSON strings,
    so a token can appear escaped there and verbatim once decoded.
    """
    if not text or not secrets:
        return text
    forms = set()
    for secret in secrets:
        forms.add(secret)
        forms.add(json.dumps(secret)[1:-1])
        forms.add(json.dumps(secret, ensure_ascii=False)[1:-1])
    # Longest first, so a secret containing another is replaced whole.
    for form in sorted(forms, key=len, reverse=True):
        if form:
            text = text.replace(form, CODEX_AUTH_REDACTION)
    return text
