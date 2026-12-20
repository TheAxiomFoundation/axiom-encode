"""Helpers for running the Codex CLI used by Axiom Encode."""

from __future__ import annotations

import json
import os
import pwd
import shutil
import signal
import subprocess
from pathlib import Path

DEFAULT_CODEX_REASONING_EFFORT = "low"
# Allow two 45-second shutdown waits (see issue #2527), plus 5 seconds to exit.
CODEX_SHUTDOWN_GRACE_SECONDS = 95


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


# Codex permission profile for every command the model runs (Codex 0.159+).
# The sandbox modes alone (`read-only`, `workspace-write`) let a command read
# any file on the disk, so a model could open the policy checkouts, the
# corpus, the replaced module a route-N encode must not see, or the login
# file. The profile keeps every file readable (`:root`) except the account's
# home folder and the named paths, and gives the work folder back by its exact
# path (a more specific entry wins over the home deny; `:workspace` does not).
# Codex drops a profile without a message when the mode comes from `-s` /
# `--sandbox`, so the mode is set with `-c sandbox_mode=...` next to it.
CODEX_PERMISSION_PROFILE = "axiom_encode_work_folder"
_CONFINED_SANDBOX_MODES = ("read-only", "workspace-write")
# Folders inside a writable work folder that `workspace-write` keeps
# read-only; the profile replaces the mode's own rules, so it repeats them.
_PROTECTED_WORK_SUBFOLDERS = (".git", ".codex", ".agents")


def account_home() -> Path:
    """The account's home folder from the user database, not ``$HOME``.

    The signing supervisor starts the encoder with ``HOME`` set to the trusted
    Python runtime, so ``Path.home()`` there names that runtime (which the
    model's ``python3`` needs) and not the folder that holds the checkouts.
    """
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:
        return Path.home()


def _real_and_literal(path: Path | str) -> list[str]:
    literal = os.path.abspath(os.fspath(path))
    real = os.path.realpath(literal)
    return [literal] if real == literal else [literal, real]


def codex_sandbox_executable(executable: str) -> str:
    """The Codex path to start when its commands run under the profile.

    Codex starts itself again inside the sandbox (to read AGENTS.md and for
    ``apply_patch``). A link inside the home folder, such as
    ``~/.local/bin/codex`` into ``~/.codex/packages/.../current``, then fails
    to start, because a hop of the link is denied. Outside the trusted runtime
    the link is resolved first; the trusted runtime starts its hash-verified
    binary by the exact path it bound.
    """
    if os.getenv("AXIOM_ENCODE_TRUSTED_RUNTIME") == "1" and os.getenv("CODEX_HOME"):
        return executable
    located = executable if os.path.isabs(executable) else shutil.which(executable)
    return os.path.realpath(located) if located else executable


def _executable_folder(executable: str | None) -> list[Path]:
    if not executable:
        return []
    located = executable if os.path.isabs(executable) else shutil.which(executable)
    if not located:
        return []
    return [Path(located).parent, Path(os.path.realpath(located)).parent]


def codex_sandbox_args(
    sandbox_mode: str,
    work_dir: Path | str,
    *,
    codex_home: Path | str,
    codex_executable: str | None = None,
    deny: tuple[Path | str, ...] = (),
    keep_readable: tuple[Path | str, ...] = (),
) -> list[str]:
    """The sandbox arguments for ``codex exec``: the mode and the profile.

    For ``read-only`` and ``workspace-write``, every file stays readable
    (``:root``) except the account's home folder (``account_home()``), the
    Codex home (``codex_home``, with its login file named on its own, since
    it may be a link) and the ``deny`` paths. ``work_dir`` is readable, and
    writable in ``workspace-write`` together with the temp folders, except its
    ``.git``, ``.codex`` and ``.agents`` folders, as the mode itself allows.
    Codex's helper commands on PATH (``<codex_home>/tmp``), its shell
    snapshots, the folder of the Codex executable (it runs itself for
    ``apply_patch``) and the ``keep_readable`` paths stay readable. A more
    specific entry wins. Paths are given as written and resolved, because the
    sandbox checks resolved paths and a link such as ``/var`` differs. Any
    other mode is passed through unchanged with ``--sandbox``.
    """
    if sandbox_mode not in _CONFINED_SANDBOX_MODES:
        return ["--sandbox", sandbox_mode]
    writable = sandbox_mode == "workspace-write"
    codex_home = Path(codex_home)
    work = _real_and_literal(work_dir)
    keep = [
        candidate
        for path in (
            codex_home / "tmp",
            codex_home / "shell_snapshots",
            *_executable_folder(codex_executable),
            *keep_readable,
        )
        for candidate in _real_and_literal(path)
    ]
    # A kept folder that holds the home folder would reopen all of it.
    homes = _real_and_literal(account_home())
    keep = [
        candidate
        for candidate in keep
        if not any(
            home == candidate or home.startswith(candidate.rstrip(os.sep) + os.sep)
            for home in homes
        )
    ]
    entries: dict[str, str] = {":root": "read"}
    if writable:
        # `workspace-write` also lets commands write the temp folders (a zsh
        # here-document needs one).
        entries |= {":tmpdir": "write", ":slash_tmp": "write"}
    for path in (account_home(), codex_home, codex_home / "auth.json", *deny):
        for candidate in _real_and_literal(path):
            if candidate != os.sep and candidate not in work and candidate not in keep:
                entries[candidate] = "none"
    for candidate in keep:
        entries.setdefault(candidate, "read")
    for candidate in work:
        entries[candidate] = "write" if writable else "read"
        if writable:
            for name in _PROTECTED_WORK_SUBFOLDERS:
                entries[os.path.join(candidate, name)] = "read"
    table = ",".join(
        f"{json.dumps(key, ensure_ascii=False)}={json.dumps(value)}"
        for key, value in entries.items()
    )
    return [
        "-c",
        f"sandbox_mode={json.dumps(sandbox_mode)}",
        "-c",
        f'default_permissions="{CODEX_PERMISSION_PROFILE}"',
        "-c",
        f"permissions.{CODEX_PERMISSION_PROFILE}.filesystem={{{table}}}",
    ]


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
