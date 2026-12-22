"""Shared privacy checks for telemetry sent to the public dashboard."""

from __future__ import annotations

import getpass
import json
import os
import re
import socket
from collections import Counter
from collections.abc import Collection, Iterable, Iterator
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
# Possessive, so a long line keeps no backtracking state for each character.
_POSIX_HOME_TAIL = r"""(?:[^"'`<>|;\r\n\\]++|\\(?![nrt"']))*+"""
# Quoted output (a repr, a line of JSON inside a message) writes a line break as
# a backslash and a letter, and a curly quote as a backslash, "u" and four hex
# digits. Those characters are not part of the word after them.
_AFTER_ESCAPE = r"(?:(?<=\\[nrtbf])|(?<=\\u[0-9a-fA-F]{4}))"
# The same, but of the "u" escapes only spaces and punctuation: an escaped letter
# belongs to a word, and a section sign to a citation.
_AFTER_ESCAPED_MARK = (
    r"(?:(?<=\\[nrtbf])"
    r"|(?<=\\u(?:00[0-9ab]|20[0-9a-f]|30[0-9a-f])[0-9a-f])(?<!\\u00a7))"
)
_LOCAL_PATH_RE = re.compile(
    "|".join(
        (
            # file: URLs and Windows drive or UNC paths
            rf"(?:(?<![A-Za-z0-9])|{_AFTER_ESCAPE})file:/+{_HOME_TAIL}",
            rf"(?:(?<![A-Za-z0-9])|{_AFTER_ESCAPE})"
            rf"[A-Za-z]:[\\/](?=[^\\/\s\"']+[\\/]){_HOME_TAIL}",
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
            rf"(?:(?<![A-Za-z0-9._~/:§-])|{_AFTER_ESCAPED_MARK})"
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


# Possessive: a plain repeat keeps state for every character, which took about
# 500 MB for an error text of 1 MB.
_JSON_STRING_RE = re.compile(r'"(?:[^"\\]++|\\.)*+"')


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


def privacy_violations(row: Any, sensitive_tokens: Iterable[str]) -> list[str]:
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


# Fields whose value is a word of the encoder's own, such as a status or a check
# id. An account can share such a word ("encoder"), so these values are not
# compared with the names of this machine.
_ENCODER_WORD_FIELDS = frozenset(
    {
        "agent_model",
        "agent_type",
        "category",
        "check",
        "check_registry_sha256",
        "class",
        "data_source",
        "encoder_run_id",
        "encoder_version",
        "error_type",
        "fingerprint",
        "finished_at",
        "gate",
        "github_run_id",
        "github_run_url",
        "id",
        "message_sha256",
        "model",
        "outcome",
        "schema",
        "session_id",
        "started_at",
        "status",
        "subclass",
        "synced_at",
        "timestamp",
    }
)
_ENCODER_WORD_RE = re.compile(r"[\w.:+/-]{1,200}")
# Fields that name a provision. A citation path is public, and its words can look
# like a key: "us-ak/statute/sess-2023-chapter-12-section-4".
_PROVISION_FIELDS = frozenset(
    {"citation", "citation_path", "clause", "locator", "module"}
)
_PROVISION_PATH_RE = re.compile(r"(?:path:)?[a-z]{2}(?:-[a-z0-9]+)*(?:/[\w.,()§:+-]+)+")
_FIELD_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def withheld_text(kinds: Iterable[str]) -> str:
    """What a row says in place of a text that was held back."""
    return f"<withheld: {', '.join(kinds)}>"


def _checked_text(
    text: str, sensitive_tokens: Collection[str], counts: Counter
) -> tuple[str, list[str]]:
    """``text`` scrubbed, and the kinds of private text a check still finds."""
    # Before the scrub too: it can take half of a credential away.
    kinds = set(auth_material_in(text))
    replaced: Counter = Counter()
    cleaned = _scrub_text(text, replaced)
    kinds.update(privacy_violations(cleaned, sensitive_tokens))
    if not kinds:
        counts.update(replaced)
    return cleaned, sorted(kinds)


def scrub_or_withhold(
    value: Any,
    sensitive_tokens: Collection[str],
    counts: Counter,
    withheld: dict[str, list[str]],
    *,
    field: str = "",
    name: str = "",
) -> Any:
    """``value`` scrubbed, with each string that still fails a check held back.

    For a row that is sent whatever its text holds. A string that fails becomes
    ``<withheld: kinds>`` and stays a string; numbers, flags and nulls are kept.
    ``withheld`` gets the kinds of each finding by field, such as
    ``iterations[0].errors[0].message``, never the text. A value with nothing
    private in it comes back unchanged.
    """
    if isinstance(value, str):
        if name in _PROVISION_FIELDS and _PROVISION_PATH_RE.fullmatch(value):
            return value
        if name in _ENCODER_WORD_FIELDS and _ENCODER_WORD_RE.fullmatch(value):
            sensitive_tokens = ()
        cleaned, kinds = _checked_text(value, sensitive_tokens, counts)
        if not kinds:
            return cleaned
        withheld[field] = kinds
        return withheld_text(kinds)
    if isinstance(value, dict):
        row: dict = {}
        accounts = {token.casefold() for token in sensitive_tokens}
        for key, item in value.items():
            label, kinds = key, []
            if isinstance(key, str):
                # The encoder wrote its field names and the columns of the row, so
                # an account like "agent" inside "agent_type" is chance.
                own_word = _FIELD_NAME_RE.fullmatch(key) and (
                    not field or key.casefold() not in accounts
                )
                label, kinds = _checked_text(
                    key, () if own_word else sensitive_tokens, counts
                )
                # The name of a credential counts only beside a value; a number
                # stands for any value here.
                beside = item if item is None or isinstance(item, bool) else 0
                kinds = sorted({*kinds, *auth_material_in({key: beside})})
                if kinds:
                    label = withheld_text(kinds)
                # Two names can become the same text; keep both values.
                first, copies = label, 1
                while label in row:
                    copies += 1
                    label = f"{first} {copies}"
            where = f"{field}.{label}" if field else str(label)
            if kinds:
                withheld[where] = kinds
            if any(kind.startswith("auth_material:") for kind in kinds) and isinstance(
                item, (str, dict, list, tuple)
            ):
                # What stands beside such a name can be the credential itself.
                row[label] = (
                    withheld_text(kinds)
                    if isinstance(item, str)
                    else {}
                    if isinstance(item, dict)
                    else []
                )
                continue
            # The check definitions in an issue document are fixed public text.
            definitions = key == "checks" and "check_registry_sha256" in value
            row[label] = scrub_or_withhold(
                item,
                () if definitions else sensitive_tokens,
                counts,
                withheld,
                field=where,
                name=key if isinstance(key, str) else "",
            )
        return row
    if isinstance(value, (list, tuple)):
        return [
            scrub_or_withhold(
                item,
                sensitive_tokens,
                counts,
                withheld,
                field=f"{field}[{index}]",
                name=name,
            )
            for index, item in enumerate(value)
        ]
    return value
