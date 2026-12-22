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
# Quoted output (a repr, a line of JSON or YAML inside a message, a URL) writes a
# line break, a space or a quote as an escape: "\n", "\xa0", "\u201c", "\_",
# "\302\240", "%20". Its last character is not part of the word after it.
_AFTER_ESCAPE = (
    r"(?:(?<=\\[nrtbfvae0-7_NLP])|(?<=\\[0-7]{2})|(?<=\\[0-7]{3})"
    r"|(?<=\\x[0-9a-fA-F]{2})|(?<=\\u[0-9a-fA-F]{4})|(?<=\\U[0-9a-fA-F]{8})"
    r"|(?<=%(?:0[9aAdD]|2[0-7a-cfA-CF]|3[a-fA-F]|[57][bB])))"
)
# The same, but of the numbered escapes only spaces and punctuation: an escaped
# letter belongs to a word, and a section sign to a citation. A UTF-8 letter takes
# two bytes, of which the first is c3 or higher; an emoji in JSON takes two "\u".
_AFTER_ESCAPED_MARK = (
    r"(?:(?<=\\[nrtbfvae0-7_NLP])|(?<=\\[0-7]{2})|(?<=\\[01][0-7]{2})"
    r"|(?<=\\302\\240)|(?<=\\342\\200\\[0-7]{3})"
    r"|(?<=\\x[0-9ab][0-9a-f])(?<!\\xa7)"
    r"(?<!\\x(?:c[3-9a-f]|d[0-9a-f])\\x[0-9a-f]{2})"
    r"|(?<=\\u(?:00[0-9ab]|2[0-9ab][0-9a-f]|30[0-9a-f]|d[c-f][0-9a-f]|fe[0f]|fff)"
    r"[0-9a-f])(?<!\\u00a7)"
    r"|(?<=\\U[0-9a-f]{8})|(?<=%(?:20|22|2f|3d)))"
)
# A terminal code for a color, a cursor or a character set, as it is or written as
# an escape. Its last letter is not part of the word after it.
_COLOR_CODE = (
    r"(?:\x1b|\\(?:u001[bB]|x1[bB]|033|e))(?:\[[0-9;:?]*+[A-Za-z]|\([A-Za-z0-9])"
)
# What makes "Schedule A:\nIncome\nExpenses" a heading and not the folder "nIncome"
# on a drive: a capital after the escaped line break, or line breaks as the only
# escapes up to the end, with no file name between them. A period in "273.9" or
# "U.S.C." is no file name. Bounded, because each "a:\n" of a long text looks ahead.
_LINE_WORDS = (
    r"(?:[^\\/\"'\r\n.]|\.(?![A-Za-z0-9])|(?<=[0-9])\.(?=[0-9])"
    r"|(?<=[^A-Za-z0-9][A-Za-z])\.){0,400}+"
)
_HEADING_BREAK = (
    rf"\\(?-i:(?:r\\)?n(?:[A-Z]|{_LINE_WORDS}"
    rf"(?:\\(?:r\\)?n{_LINE_WORDS}){{1,40}}+(?![\\/.])))"
)


def _start(not_after: str, escape: str = _AFTER_ESCAPE) -> str:
    """Where a match can start: not after a character of ``not_after``.

    An escape or a color code in front doesn't count. The match takes the color
    code along, because a lookbehind can't have a variable width.
    """
    return rf"(?:(?<![{not_after}])|{escape}|{_COLOR_CODE})"


_LOCAL_PATH_RE = re.compile(
    "|".join(
        (
            # file: URLs and Windows drive or UNC paths. "amount_b:\n\" is a formula
            # line in quoted YAML: "\n" alone is no folder.
            rf"{_start('A-Za-z0-9')}file:/+{_HOME_TAIL}",
            rf"{_start('A-Za-z0-9')}[A-Za-z]:"
            rf"(?!\\(?-i:[nrt]|u[0-9a-fA-F]{{4}})[\\/]|{_HEADING_BREAK})"
            rf"[\\/](?=[^\\/\s\"']+[\\/]){_HOME_TAIL}",
            rf"\\\\[A-Za-z0-9._$-]+\\{_HOME_TAIL}",
            rf"{_start('A-Za-z0-9._-')}\\(?:users|home)\\{_HOME_TAIL}",
            # home folders; not a ``home`` segment inside a relative path or a URL.
            # A flag of one letter can stand right before: "-I/home/...".
            rf"(?:{_start('A-Za-z0-9._-')}|(?<=(?<![A-Za-z0-9._-])-[A-Za-z]))"
            rf"/(?:users|home)/{_POSIX_HOME_TAIL}",
            rf"{_start('A-Za-z0-9._/-')}~[A-Za-z0-9._-]*/"
            rf"(?=[A-Za-z0-9._-]+/){_POSIX_HOME_TAIL}",
            rf"\$\{{?HOME\b\}}?(?:/{_POSIX_HOME_TAIL})?",
            # a home folder below another root: "/mnt/c/Users/...", "/scratch/home/..."
            rf"{_start('A-Za-z0-9._~/-')}/(?:{_PATH_ROOTS})/"
            r"(?:(?!(?:users|home)/)[^\s\"'`<>|,;)\]}/]*+/)*+"
            rf"(?:users|home)/{_POSIX_HOME_TAIL}",
            rf"{_start('A-Za-z0-9._~/:§-', _AFTER_ESCAPED_MARK)}"
            r"/(?:(?!(?:users|home)/)[A-Za-z0-9_.-]++/)++"
            rf"(?:users|home)/{_POSIX_HOME_TAIL}",
            # other system roots
            rf"{_start('A-Za-z0-9._~/-')}/(?:{_PATH_ROOTS})/{_PATH_TAIL}",
            # any other absolute path of three segments or more
            rf"{_start('A-Za-z0-9._~/:§-', _AFTER_ESCAPED_MARK)}"
            rf"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]{_PATH_TAIL}",
        )
    ),
    re.IGNORECASE,
)
# The final check looks for these even where the scrub pattern found no path.
_HOME_ROOT_RE = re.compile(
    rf"{_start('A-Za-z0-9._-')}[\\/](?:users|home)[\\/]", re.IGNORECASE
)
_EMAIL_RE = re.compile(
    rf"(?:(?<![A-Za-z0-9._%+-])|{_COLOR_CODE})[A-Za-z0-9._%+-]{{1,64}}"
    r"(?:(?:@|%40)(?:[A-Za-z0-9-]{1,63}\.){1,8}[A-Za-z]{2,24}|@localhost\b)"
)
_WORD_START = rf"(?:\b|{_AFTER_ESCAPE}|{_COLOR_CODE})"
# The name of a rule or a provision can start like a key: "sess-2023-chapter-12" is
# a session law. A name holds only lower-case words and plain numbers. A word has
# at most 19 letters and a number at most 8 digits (a date), because an unbroken run
# of 20 can be a whole key.
_NAME = r"(?:(?:[a-z]{1,19}+|[0-9]{1,8}+)(?![A-Za-z0-9])[-_]*+){1,40}+(?![A-Za-z0-9])"
# Words that go on after the name of a flag in a sentence.
_FLAG_PROSE = (
    r"(?:is|are|was|were|be|or|and|to|in|on|of|for|from|with|without|if|when|that"
    r"|which|must|may|can|cannot|could|should|has|have|does|did|needs?|takes|expects"
    r"|requires?|options?|flags?|arguments?|values?|not|no|the|a|an|as|at|by|it|this"
    r"|then|but|set|given|missing)"
)
_AUTH_MATERIAL_RES = (
    (
        "jwt",
        # From the first "eyJ" of a run only: where that one fails, a later one
        # fails too, and to try each of them takes quadratic time.
        re.compile(
            r"(?<![A-Za-z0-9_-])(?>[A-Za-z0-9_-]*?eyJ)[A-Za-z0-9_-]{10,}+"
            r"\.[A-Za-z0-9_-]{10}"
        ),
    ),
    (
        "api_key",
        re.compile(
            # Supabase project keys. A bare ``sb`` prefix is not a key:
            # "sb_1383_..." and "sb-1383-..." are bill names.
            rf"{_WORD_START}(?:sb_(?:secret|publishable)[-_][A-Za-z0-9_-]+"
            # ``sk_`` also starts the names of Saskatchewan rules. There it needs a
            # form of Stripe's keys, or a run that is longer than a word; one short
            # word can stand before the run ("sk_prod_"). After "sk_live_" and
            # "sk_test_" words are a key too.
            r"|sk_(?:live|test)_[A-Za-z0-9_-]{20}"
            r"|(?:sk-|sk_(?=org_|(?:[a-z]{2,10}_)?[A-Za-z0-9]{20})"
            r"|(?:sbp|sess|gh[pousr]|github_pat|glpat)[-_])"
            rf"(?!{_NAME})[A-Za-z0-9_-]{{20}}"
            r"|hf_[A-Za-z0-9]{20}"
            r"|A[KS]IA[0-9A-Z]{16}\b"
            r"|AIza[A-Za-z0-9_-]{30}"
            r"|(?:xox[abprs]|xapp)-[A-Za-z0-9-]{10})"
        ),
    ),
    (
        "bearer",
        # The token must hold a digit or "=": "Basic Responsibilities" is prose.
        re.compile(
            rf"(?i){_WORD_START}(?:bearer|basic)"
            # Quoted output writes the space as an escape too.
            rf"(?:\s++|%20|\\++(?:[nrt_\s]|u00[2a]0|x[2a]0|040)|{_COLOR_CODE})++"
            r"(?=[A-Za-z._~+/-]{0,400}[0-9=])"
            r"[A-Za-z0-9._~+/=-]{16}"
        ),
    ),
    (
        "token_field",
        re.compile(
            rf"(?i)(?:{_WORD_START}|_)(?:access|refresh|id)_token\b"
            # "unexpected token: name" is prose: the value must hold a letter
            # beside a digit. It can hold a colon, but a rule id ("us:..."), a
            # URL, a hash and a time are no token.
            r"|token\\*+[\"']?\s*+[=:]\s*+\\*+[\"']?"
            r"(?![a-z]{2}(?:-[a-z]{2,4})?:|(?:https?|sha256):"
            r"|[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:)"
            r"(?=[A-Za-z0-9._~+/=:-]{0,64}?(?:[a-z][0-9]|[0-9][a-z]))"
            r"[A-Za-z0-9._~+/=:-]{16}"
        ),
    ),
    (
        "credential_field",
        re.compile(
            r"(?i)(?:password|passwd|api[_-]?key|secret[_-]?(?:access[_-]?)?key"
            r"|access[_-]?key[_-]?id|session[_-]?token(?!s)"
            r"|x-(?:amz|goog)-(?:credential|signature|security-token)"
            r"|client[_-]?secret|service[_-]?role[_-]?key"
            r"|(?:signing|private)[_-]?key(?!_?(?:id|name|sha256|fingerprint)\b)"
            r")[A-Za-z0-9_]{0,40}"
            # A quote inside quoted text carries one or more backslashes.
            r"\\*[\"']?\s*[=:]\s*(?!(?:true|false|null|none)\b)\S"
            # A flag and its value: "--password X", or two items of a list. "--token
            # is required" is prose, and "--token TOKEN" a usage line.
            rf"|{_start('A-Za-z0-9_-')}--(?:[a-z0-9]{{1,20}}[-_]){{0,3}}"
            r"(?:password|passwd|(?:api|access|secret)[-_]?key|token|secret)"
            r"(?:\\*[\"']\s*+,\s*+\\*[\"'](?!--)"
            rf"|(?:=|\s++(?!{_FLAG_PROSE}(?![\w-])))\\*[\"']?"
            r"(?!--|[<$*{\[]|(?-i:(?:[A-Z]+_)*(?:PASSWORD|KEY|TOKEN|SECRET|VALUE)\b)))"
            r"[^\s\"'\\]"
        ),
    ),
    (
        "url_credential",
        # The user name can be empty: "redis://:password@host".
        re.compile(r"://[^/\s:@]*:[^@/\s]+@|hooks\.slack\.com/services/\w"),
    ),
    (
        "private_key",
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"),
    ),
)
_MIN_SENSITIVE_TOKEN_LENGTH = 4

# How often the scrub looks at a text. What stood behind an address can read as a
# path once the address is gone; a text that still changes after this is hostile.
_SCRUB_PASSES = 5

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


# Possessive: a plain repeat keeps state for every character of a long text.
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
    for _ in range(_SCRUB_PASSES):
        text, paths = _LOCAL_PATH_RE.subn(PATH_PLACEHOLDER, text)
        text, emails = _EMAIL_RE.subn(EMAIL_PLACEHOLDER, text)
        if paths:
            counts["local_path"] += paths
        if emails:
            counts["email"] += emails
        if not paths and not emails:
            break
    # A path or an address that is still there fails the check after the scrub.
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
        "agent_type",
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
        "outcome",
        "schema",
        "started_at",
        "status",
        "subclass",
        "synced_at",
        "timestamp",
    }
)
_ENCODER_WORD_RE = re.compile(r"[\w.:+/-]{1,200}")
# The user types the model. Only a name made of these words and numbers is free of
# the comparison: "claude" can be an account too.
_MODEL_FIELDS = frozenset({"agent_model", "model"})
_MODEL_WORD = (
    r"(?:claude|codex|gemini|gpt|opus|sonnet|haiku|fable|luna|sol|terra|astra|mini"
    r"|nano|flash|pro|max|preview|latest|[0-9]{1,8})"
)
_PUBLIC_MODEL_RE = re.compile(rf"{_MODEL_WORD}(?:[-.]{_MODEL_WORD}){{0,9}}")
_FIELD_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


# A letter, a colon and an escaped line break in the quoted text of a module.
_MODULE_BREAK_RE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]):(?:\\r)?\\n")

# What a row says instead of a class that was made from the words of a message.
UNCLASSIFIED = "unclassified"
# The classes that ``evals.classify_validation_issue`` knows by name. It joins the
# first words of any other message with "_", cut to 60 characters.
_NAMED_MESSAGE_CLASSES = frozenset(
    {
        "companion_coverage",
        "compile",
        "concept_registry",
        "embedded_source",
        "fixture_execution",
        "import_resolution",
        "oracle_coverage",
        "proof_atoms",
        "schema",
        "ungrounded_literal",
        UNCLASSIFIED,
    }
)
_MESSAGE_WORDS_RE = re.compile(r"[a-z]+(?:_[a-z]+)*_?")


def _message_class(name: Any) -> str | None:
    """``name`` when it is a class made of the words of a message."""
    if (
        isinstance(name, str)
        and name not in _NAMED_MESSAGE_CLASSES
        and _MESSAGE_WORDS_RE.fullmatch(name)
    ):
        return name
    return None


def _issue_message(value: dict) -> str | None:
    """The message of a recorded validation issue; None for any other dictionary."""
    if "message_class" in value:
        text = value.get("detail")
    elif "kind" in value:
        text = value.get("message")
    else:
        return None
    return text if isinstance(text, str) else None


def without_message_words(row: Any, sensitive_tokens: Collection[str]) -> Any:
    """``row`` without the names that were made from the words of a private message.

    An issue without a declared check is classed by the first words of its message:
    "login failed, password: x" gives "login_failed_password_x". So where the scrub
    or the check changes a message, its class, and the count under that class,
    become ``unclassified``. The same goes for a class with a word that the message
    in the row doesn't show, because the encoder cut the message or left it out.
    Counts that get the same name are added. A category that the cleaned message no
    longer starts with becomes null. Everything else stays as it is.
    """
    seen: set[str] = set()
    private: set[str] = set()

    def collect(value: Any) -> None:
        if isinstance(value, dict):
            text = _issue_message(value)
            if text is not None:
                name = _message_class(value.get("message_class", value.get("kind")))
                if name and value.get("check") is not None:
                    seen.add(name)
                elif name:
                    cleaned, kinds = _checked_text(text, sensitive_tokens, Counter())
                    letters = text.casefold()
                    shown = all(word in letters for word in name.split("_"))
                    if shown and not kinds and cleaned == text:
                        seen.add(name)
                    elif shown or "message_class" in value or "check" in value:
                        # Any other kind beside a message is a word of its writer.
                        private.add(name)
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    def rebuild(value: Any) -> Any:
        if isinstance(value, (list, tuple)):
            return [rebuild(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: rebuild(item) for key, item in value.items()}
        text = _issue_message(value)
        if text is not None:
            if value.get("check") is None:
                for field in ("message_class", "kind"):
                    if _message_class(value.get(field)) in private:
                        result[field] = UNCLASSIFIED
            category = value.get("category")
            if isinstance(category, str) and not _is_declared(category, value):
                cleaned, kinds = _checked_text(text, sensitive_tokens, Counter())
                if (kinds or cleaned != text) and (
                    kinds or not cleaned.startswith(f"[{category}]")
                ):
                    result["category"] = None
        counts = value.get("validation_failure_counts")
        if isinstance(counts, dict):
            # A class whose messages were all left out of the list.
            cut = bool(value.get("validation_failures_truncated"))
            result["validation_failure_counts"] = renamed = {}
            for key, count in counts.items():
                gate, _, name = str(key).partition(":")
                if _message_class(name) and (
                    name in private or (cut and name not in seen)
                ):
                    key = f"{gate}:{UNCLASSIFIED}"
                numbers = isinstance(count, int) and isinstance(renamed.get(key), int)
                renamed[key] = renamed[key] + count if numbers else count
        return result

    collect(row)
    return rebuild(row)


def _is_declared(category: str, issue: dict) -> bool:
    """Whether ``category`` is that of the declared check of ``issue``."""
    return f"{issue.get('check') or ''}/".startswith(f"{category}/")


def withheld_text(kinds: Iterable[str]) -> str:
    """What a row says in place of a text that was held back."""
    return f"<withheld: {', '.join(kinds)}>"


def _checked_text(
    text: str,
    sensitive_tokens: Collection[str],
    counts: Counter,
    *,
    whole: bool = False,
) -> tuple[str, list[str]]:
    """``text`` scrubbed, and the kinds of private text a check still finds.

    With ``whole``, for a module, what the scrub would replace is a finding too, and
    the text comes back as it was.
    """
    # Before the scrub too: it can take half of a credential away.
    kinds = set(auth_material_in(text))
    replaced: Counter = Counter()
    # In a module, "Schedule A:\nincome" is a heading, whatever word follows.
    read = _MODULE_BREAK_RE.sub(r"\1:\n", text) if whole else text
    cleaned = _scrub_text(read, replaced)
    kinds.update(privacy_violations(cleaned, sensitive_tokens))
    if whole:
        kinds.update(replaced)
        cleaned = text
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
    ``rulespec_content`` fails also when the scrub alone would change it.
    ``withheld`` gets the kinds of each finding by field, such as
    ``iterations[0].errors[0].message``, never the text. A value with nothing
    private in it comes back unchanged.
    """
    if isinstance(value, str):
        if (name in _ENCODER_WORD_FIELDS and _ENCODER_WORD_RE.fullmatch(value)) or (
            name in _MODEL_FIELDS and _PUBLIC_MODEL_RE.fullmatch(value)
        ):
            sensitive_tokens = ()
        # A module with one word replaced reads as other rules.
        whole = name == "rulespec_content"
        cleaned, kinds = _checked_text(value, sensitive_tokens, counts, whole=whole)
        if not kinds:
            return cleaned
        withheld[field] = kinds
        return withheld_text(kinds)
    if isinstance(value, dict):
        row: dict = {}
        copies: Counter = Counter()
        accounts = [f"_{token.casefold()}_" for token in sensitive_tokens]
        for key, item in value.items():
            label, kinds = key, []
            if isinstance(key, str):
                # The columns of the row are the encoder's own, so an account like
                # "agent" inside "agent_type" is chance. Below them, a name is
                # compared word by word: "count" is no part of "accounts".
                words = f"_{key.casefold()}_"
                own_word = _FIELD_NAME_RE.fullmatch(key) and not (
                    field and any(account in words for account in accounts)
                )
                label, kinds = _checked_text(
                    key, () if own_word else sensitive_tokens, counts
                )
                # The name of a credential counts only beside a value. One text
                # that looks like a token stands for every text and list.
                scalar = item is None or isinstance(item, (bool, int, float))
                beside = item if scalar else "a1" * 8
                kinds = sorted({*kinds, *auth_material_in({key: beside})})
                if kinds:
                    label = withheld_text(kinds)
                # Two names can become the same text; keep both values.
                first = label
                while label in row:
                    copies[first] += 1
                    label = f"{first} {copies[first] + 1}"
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
            # The check definitions in an issue document are fixed public text, and
            # so is the category of a declared check.
            declared = (key == "checks" and "check_registry_sha256" in value) or (
                key == "category"
                and isinstance(item, str)
                and _is_declared(item, value)
            )
            row[label] = scrub_or_withhold(
                item,
                () if declared else sensitive_tokens,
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
