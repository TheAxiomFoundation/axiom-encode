"""Shared privacy checks for telemetry sent to the public dashboard."""

from __future__ import annotations

import getpass
import json
import os
import re
import socket
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

# Machine-local paths, wherever they sit in a string. A path under a home
# root runs to the end of its line or quote, because a user folder may hold
# spaces; any other path stops at the first space or closing mark.
_PATH_ROOTS = (
    "users|home|root|opt|private|var|tmp|usr|etc|volumes|mnt|srv|library|"
    "applications|system|nix|data|workspace|github|run|media|app|__w"
)
_PATH_TAIL = r"""[^\s"'`<>|,;)\]}]*"""
_HOME_TAIL = r"""[^"'`<>|;\r\n]*"""
_LOCAL_PATH_RE = re.compile(
    "|".join(
        (
            # file: URLs and Windows drive or UNC paths
            rf"(?<![A-Za-z0-9])file:/+{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?=[^\\/\s\"']+[\\/]){_HOME_TAIL}",
            rf"\\\\[A-Za-z0-9._$-]+\\{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9._-])\\(?:users|home)\\{_HOME_TAIL}",
            # home folders; not a ``home`` segment inside a relative path or a URL
            rf"(?<![A-Za-z0-9._-])/(?:users|home)/{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9._/-])~[A-Za-z0-9._-]*/(?=[A-Za-z0-9._-]+/){_HOME_TAIL}",
            rf"\$\{{?HOME\b\}}?(?:/{_HOME_TAIL})?",
            # other system roots
            rf"(?<![A-Za-z0-9._~/-])/(?:{_PATH_ROOTS})/{_PATH_TAIL}",
            # any other absolute path of three segments or more
            rf"(?<![A-Za-z0-9._~/:§-])/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]{_PATH_TAIL}",
        )
    ),
    re.IGNORECASE,
)
# The final check looks for these even where the scrub pattern found no path.
_HOME_ROOT_RE = re.compile(
    r"(?<![A-Za-z0-9._-])[\\/](?:users|home)[\\/]", re.IGNORECASE
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}(?:@|%40)"
    r"(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}"
    r"|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@localhost\b"
)
_AUTH_MATERIAL_RES = (
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    (
        "api_key",
        re.compile(
            # Supabase project keys. A bare ``sb`` prefix is not a key:
            # "sb_1383_..." and "sb-1383-..." are bill names.
            r"\bsb_(?:secret|publishable)[-_][A-Za-z0-9_-]+"
            r"|\b(?:sk|sbp|sess|ghp|gho|ghu|ghs|ghr|github_pat)"
            r"[-_][A-Za-z0-9_-]{20,}"
            r"|\bAKIA[0-9A-Z]{16}\b"
            r"|\bxox[abprs]-[A-Za-z0-9-]{10,}"
        ),
    ),
    (
        "bearer",
        # The token must hold a digit or "=": "Basic Responsibilities" is prose.
        re.compile(
            r"(?i)\b(?:bearer|basic)\s+(?=[A-Za-z._~+/-]{0,400}[0-9=])"
            r"[A-Za-z0-9._~+/=-]{16,}"
        ),
    ),
    ("token_field", re.compile(r"(?i)\b(?:access|refresh|id)_token\b")),
    (
        "credential_field",
        re.compile(
            r"(?i)(?:password|passwd|api[_-]?key|secret[_-]?key|client[_-]?secret)"
            r"[A-Za-z0-9_]{0,40}[\"']?\s*[=:]\s*(?!(?:true|false|null|none)\b)\S"
        ),
    ),
    ("url_credential", re.compile(r"://[^/\s:@]+:[^@/\s]+@")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_MIN_SENSITIVE_TOKEN_LENGTH = 4

PATH_PLACEHOLDER = "<local-path>"
EMAIL_PLACEHOLDER = "<email>"


def machine_sensitive_tokens() -> frozenset[str]:
    """This machine's user and host names, for the final check of each row."""
    tokens: set[str] = set()
    for name in ("USER", "LOGNAME", "USERNAME"):
        tokens.add(os.environ.get(name, ""))
    try:
        tokens.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    try:
        tokens.add(Path.home().name)
    except (RuntimeError, OSError):
        pass
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = ""
    tokens.update({hostname, hostname.split(".")[0]})
    return frozenset(
        token for token in tokens if len(token) >= _MIN_SENSITIVE_TOKEN_LENGTH
    )


def _scrub_text(text: str, counts: Counter) -> str:
    text, paths = _LOCAL_PATH_RE.subn(PATH_PLACEHOLDER, text)
    text, emails = _EMAIL_RE.subn(EMAIL_PLACEHOLDER, text)
    if paths:
        counts["local_path"] += paths
    if emails:
        counts["email"] += emails
    return text


def scrub(value: Any, counts: Counter) -> Any:
    """``value`` with machine-local paths and e-mail addresses replaced.

    Walks every string, dictionary keys included. Counts the replacements in
    ``counts``.
    """
    if isinstance(value, str):
        return _scrub_text(value, counts)
    if isinstance(value, dict):
        return {
            (_scrub_text(key, counts) if isinstance(key, str) else key): scrub(
                item, counts
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [scrub(item, counts) for item in value]
    return value


def privacy_violations(row: dict, sensitive_tokens: Iterable[str]) -> list[str]:
    """Why a scrubbed row must still not be sent; empty when it may be.

    Names the kind of each finding only, never the text that matched.
    """
    text = json.dumps(row, ensure_ascii=False, sort_keys=True)
    found: list[str] = []
    if _LOCAL_PATH_RE.search(text) or _HOME_ROOT_RE.search(text):
        found.append("local_path")
    if _EMAIL_RE.search(text):
        found.append("email")
    folded = text.casefold()
    for token in sensitive_tokens:
        if len(token) >= _MIN_SENSITIVE_TOKEN_LENGTH and token.casefold() in folded:
            found.append("machine_identity")
            break
    found.extend(auth_material_kinds(text))
    return found


def auth_material_kinds(text: str) -> list[str]:
    """The kinds of auth-shaped text in ``text``, as ``auth_material:<kind>``."""
    return [
        f"auth_material:{kind}"
        for kind, pattern in _AUTH_MATERIAL_RES
        if pattern.search(text)
    ]
