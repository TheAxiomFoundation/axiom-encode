"""Shared privacy checks for telemetry sent to the public dashboard."""

from __future__ import annotations

import getpass
import json
import os
import re
import socket
from collections import Counter
from collections.abc import Iterable, Iterator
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
# The same tail, but it also ends at a line break written as an escape.
_POSIX_HOME_TAIL = r"""(?:[^"'`<>|;\r\n\\]|\\(?![nrt"']))*"""
# Quoted output (a repr, a line of JSON inside a message) writes a line break as
# a backslash and a letter. That letter is not part of the word after it.
_AFTER_ESCAPE = r"(?<=\\[nrt])"
_LOCAL_PATH_RE = re.compile(
    "|".join(
        (
            # file: URLs and Windows drive or UNC paths
            rf"(?<![A-Za-z0-9])file:/+{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9])[A-Za-z]:[\\/](?=[^\\/\s\"']+[\\/]){_HOME_TAIL}",
            rf"\\\\[A-Za-z0-9._$-]+\\{_HOME_TAIL}",
            rf"(?<![A-Za-z0-9._-])\\(?:users|home)\\{_HOME_TAIL}",
            # home folders; not a ``home`` segment inside a relative path or a URL
            rf"(?:(?<![A-Za-z0-9._-])|{_AFTER_ESCAPE})/(?:users|home)/{_POSIX_HOME_TAIL}",
            rf"(?:(?<![A-Za-z0-9._/-])|{_AFTER_ESCAPE})~[A-Za-z0-9._-]*/"
            rf"(?=[A-Za-z0-9._-]+/){_POSIX_HOME_TAIL}",
            rf"\$\{{?HOME\b\}}?(?:/{_POSIX_HOME_TAIL})?",
            # other system roots
            rf"(?:(?<![A-Za-z0-9._~/-])|{_AFTER_ESCAPE})/(?:{_PATH_ROOTS})/{_PATH_TAIL}",
            # any other absolute path of three segments or more
            rf"(?:(?<![A-Za-z0-9._~/:§-])|{_AFTER_ESCAPE})"
            rf"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]{_PATH_TAIL}",
        )
    ),
    re.IGNORECASE,
)
# The final check looks for these even where the scrub pattern found no path.
_HOME_ROOT_RE = re.compile(
    rf"(?:(?<![A-Za-z0-9._-])|{_AFTER_ESCAPE})[\\/](?:users|home)[\\/]",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}(?:@|%40)"
    r"(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}"
    r"|(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]{1,64}@localhost\b"
)
_WORD_START = rf"(?:\b|{_AFTER_ESCAPE})"
_AUTH_MATERIAL_RES = (
    ("jwt", re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    (
        "api_key",
        re.compile(
            # Supabase project keys. A bare ``sb`` prefix is not a key:
            # "sb_1383_..." and "sb-1383-..." are bill names.
            rf"{_WORD_START}(?:sb_(?:secret|publishable)[-_][A-Za-z0-9_-]+"
            r"|(?:sk|sbp|sess|ghp|gho|ghu|ghs|ghr|github_pat)[-_][A-Za-z0-9_-]{20,}"
            r"|hf_[A-Za-z0-9]{20,}"
            r"|AKIA[0-9A-Z]{16}\b"
            r"|AIza[A-Za-z0-9_-]{30,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,})"
        ),
    ),
    (
        "bearer",
        # The token must hold a digit or "=": "Basic Responsibilities" is prose.
        re.compile(
            rf"(?i){_WORD_START}(?:bearer|basic)\s+"
            r"(?=[A-Za-z._~+/-]{0,400}[0-9=])"
            r"[A-Za-z0-9._~+/=-]{16,}"
        ),
    ),
    ("token_field", re.compile(rf"(?i){_WORD_START}(?:access|refresh|id)_token\b")),
    (
        "credential_field",
        re.compile(
            r"(?i)(?:password|passwd|api[_-]?key|secret[_-]?(?:access[_-]?)?key"
            r"|client[_-]?secret|service[_-]?role[_-]?key)[A-Za-z0-9_]{0,40}"
            # A quote inside quoted text carries one or more backslashes.
            r"\\*[\"']?\s*[=:]\s*(?!(?:true|false|null|none)\b)\S"
        ),
    ),
    ("url_credential", re.compile(r"://[^/\s:@]+:[^@/\s]+@")),
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)
_MIN_SENSITIVE_TOKEN_LENGTH = 4

PATH_PLACEHOLDER = "<local-path>"
EMAIL_PLACEHOLDER = "<email>"


def machine_sensitive_tokens(*, include_home: bool = True) -> frozenset[str]:
    """This machine's user and host names, for the final check of each row.

    ``include_home`` is false where the home folder isn't named after a person.
    """
    tokens: set[str] = set()
    for name in ("USER", "LOGNAME", "USERNAME"):
        tokens.add(os.environ.get(name, ""))
    try:
        tokens.add(getpass.getuser())
    except (KeyError, OSError):
        pass
    if include_home:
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


_JSON_STRING_RE = re.compile(r'"(?:[^"\\]|\\.)*"')


def _json_literals(text: str) -> list[str] | None:
    """The string literals of ``text`` when it is a JSON object or list.

    An encode stores its outcome as JSON text inside an event. Its words must be
    read decoded: the escape for a line break or a quote can hide what follows
    it, and the escapes for two section signs look like a network path.
    """
    if text.lstrip()[:1] not in ("{", "["):
        return None
    try:
        json.loads(text)
    except (ValueError, RecursionError):
        return None
    return _JSON_STRING_RE.findall(text)


def _plain_texts(value: Any) -> Iterator[str]:
    """Every string in ``value`` as a reader sees it, dictionary keys included."""
    if isinstance(value, str):
        literals = _json_literals(value)
        if literals is None:
            yield value
        else:
            for literal in literals:
                yield from _plain_texts(json.loads(literal))
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _plain_texts(key)
            yield from _plain_texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _plain_texts(item)


def _scrub_text(text: str, counts: Counter) -> str:
    if _json_literals(text) is not None:
        # Rewrite only the literals that change, so the layout stays.
        def rewrite(match: re.Match[str]) -> str:
            decoded = json.loads(match[0])
            cleaned = _scrub_text(decoded, counts)
            return match[0] if cleaned == decoded else json.dumps(cleaned)

        return _JSON_STRING_RE.sub(rewrite, text)
    while True:
        text, paths = _LOCAL_PATH_RE.subn(PATH_PLACEHOLDER, text)
        text, emails = _EMAIL_RE.subn(EMAIL_PLACEHOLDER, text)
        if paths:
            counts["local_path"] += paths
        if emails:
            counts["email"] += emails
        if not paths and not emails:
            return text
        # Look again: what stood behind an address can read as a path now.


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
    texts = list(_plain_texts(row))
    found: list[str] = []
    if any(_LOCAL_PATH_RE.search(text) or _HOME_ROOT_RE.search(text) for text in texts):
        found.append("local_path")
    if any(_EMAIL_RE.search(text) for text in texts):
        found.append("email")
    tokens = [
        token.casefold()
        for token in sensitive_tokens
        if len(token) >= _MIN_SENSITIVE_TOKEN_LENGTH
    ]
    if any(token in text.casefold() for text in texts for token in tokens):
        found.append("machine_identity")
    found.extend(auth_material_in(row))
    return found


def auth_material_in(row: Any) -> list[str]:
    """The kinds of auth-shaped text anywhere in ``row``.

    Reads each string decoded, and the row as JSON, where a field name stands
    beside its value.
    """
    texts = [json.dumps(row, ensure_ascii=False, sort_keys=True), *_plain_texts(row)]
    kinds = {kind for text in texts for kind in auth_material_kinds(text)}
    return sorted(kinds)


def auth_material_kinds(text: str) -> list[str]:
    """The kinds of auth-shaped text in ``text``, as ``auth_material:<kind>``."""
    return [
        f"auth_material:{kind}"
        for kind, pattern in _AUTH_MATERIAL_RES
        if pattern.search(text)
    ]
