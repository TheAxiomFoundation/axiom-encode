"""Live GitHub authorization for one protected, reviewed candidate promotion.

Selectors and cached JSON are never authority. The trusted provisioner and the
protected promotion command each fetch GitHub directly. Public repositories
need no credential, so no repository token enters the signing runtime.

Which reads send a credential (``docs/reviewed-pr-promotion.md``, "Which
reads send a credential"):

- The preflight admission and the review-record reader of a signing job may
  read with the job's own read-only workflow token. Their callers take it
  from one step variable and pass it here explicitly (``read_token``,
  ``token``); this module never reads the environment. Both steps run before
  the signing supervisor is provisioned and before the signing key enters the
  job, and their result is a selector or a record that later steps check
  again, never a cached authority. The token gives these reads the workflow
  token's own budget instead of the anonymous budget of the runner address,
  which other users of that address spend too. With no token they read
  anonymously, as before.
- The root provisioner, the revalidations of the promotion command and the
  publication recheck never send a credential: they read through the
  default ``github_json``, which sends an ``Authorization`` header only when
  a caller passes a token. The provisioner builds the root attestation; the
  other two run in or after the signing steps.
"""

from __future__ import annotations

import base64
import email.utils
import hashlib
import http.client
import io
import json
import math
import pathlib
import random
import re
import sys
import threading
import time
import types
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Final, TypeVar

# The same human owners who authorize encoder signing-critical changes. Numeric
# GitHub identities prevent a recycled login from gaining signing authority.
# Changes to this policy require code-owner review, not candidate PR review.
TRUSTED_SIGNING_REVIEWERS = {6076111: "MaxGhenis", 110687043: "PavelMakarchuk"}

# What authorizes one promotion (#2301). Read at call time; there is no
# environment variable, CLI flag or repository setting.
#   False: no APPROVED review is required. The accountable act is the dispatch
#     of the protected signing run by an enrolled owner account: the live run's
#     actor (who chose the inputs) and its triggering actor (who started this
#     attempt) must be the same ``TRUSTED_SIGNING_REVIEWERS`` identity (numeric
#     id, login and type ``User``). This identifies an account, not a person:
#     a tool or agent session that holds an owner's token passes. No second
#     person sees the candidate before it is signed. An outstanding
#     changes-requested review still refuses.
#   True (or any value that is not exactly ``False``): an independent enrolled
#     owner must have approved the exact candidate head, and any account with
#     write access may dispatch. This is the rule that was in force before.
# Every other check is the same under both values.
OWNER_APPROVAL_REQUIRED: Final[bool] = False
BASIS_OWNER_APPROVAL: Final = "owner_approval"
BASIS_OWNER_DISPATCH: Final = "owner_dispatch"
# The one field of an admission that holds the evidence for each basis. A
# record names its basis; it never carries an empty approvals list.
_BASIS_EVIDENCE_FIELD: Final = {
    BASIS_OWNER_APPROVAL: "approvals",
    BASIS_OWNER_DISPATCH: "dispatcher",
}

# Automatic promotion (docs/automatic-promotion-signing.md): a third basis,
# for a run that the Actions bot started and no account approved. Off: while
# this is not exactly ``True`` the basis does not exist, the bot is not a
# valid dispatch actor, and nothing below asks the gate. This module never
# imports the gate: the caller passes ``auto_promotion_admission`` as
# ``harness_gate``, and without it the basis refuses. On, the
# gate has its own switch (``auto_promotion_gate.AUTO_PROMOTION_ENABLED``) and
# its own list of enrolled review publishers; both must admit.
#   The basis is chosen by the selector's actor, never by an input: the bot's
#   login selects ``harness``, every other login selects the owner basis in
#   force above. A harness run must have the bot as actor and as triggering
#   actor (numeric id, login and type ``Bot``) on attempt 1, and
#   ``auto_promotion_gate.decide`` must admit facts read live in this call.
HARNESS_ADMISSION_ENABLED: Final[bool] = False
BASIS_HARNESS: Final = "harness"
HARNESS_EVIDENCE_FIELD: Final = "harness"
HARNESS_ACTOR_ID: Final = 41898282
HARNESS_ACTOR_LOGIN: Final = "github-actions[bot]"
# Anonymous reads of one harness run (GitHub allows 60 an hour for one
# address): two admissions of ``18 + 4k`` reads (preflight and provisioner)
# and three revalidations of 5, ``51 + 8k`` for ``k`` units. One unit is 59.
HARNESS_MAX_UNITS: Final = 1
# v2 added ``admission_basis`` and the per-basis evidence field.
SCHEMA = "axiom-encode/live-reviewed-pr-admission/v2"
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_CANDIDATE_FILE_BYTES: Final = 10 * 1024 * 1024
# GitHub's contents API returns no content for a file over 1 MB (``encoding``
# is ``none``). A candidate file whose tree entry states more bytes than this
# is read by its Git blob id instead: one read, as for every other file.
CONTENTS_API_MAX_BYTES: Final = 1_000_000
MAX_PAGES = 10
INDEX_PATH = ".axiom/index/provisions_to_rules.json"

# --- Several units in one candidate ("batch"). ON. ----------------------------
#
# Issue #2301; ``docs/reviewed-pr-promotion.md``, "Several units in one
# candidate". With the switch on, one candidate pull request may carry up to
# ``MAX_PROMOTION_UNITS`` new modules, each with its own primary and its own
# companion. One protected run admits, validates and signs all of them, and
# writes one signed manifest per unit in the form of a single-unit promotion.
#
# The switch is a constant on encoder main, read at call time: no environment
# variable, CLI flag, dispatch input or repository setting turns it. While it
# is not exactly ``True`` this module does not know the batch forms: a selector
# with ``units`` and an admission with ``records`` are refused with the errors
# they had before the switch existed, and every single-unit read, result and
# error is unchanged.
#
# ``True`` since the hosted canary, which passed (docs, same title). Nothing
# dispatches a batch by itself: a run is a batch only when its dispatch names
# ``units``. To roll back, set this to ``False`` again; the tests pin the
# shipped value and the document in one place each.
MULTI_UNIT_PROMOTION_ENABLED: Final[bool] = True
# The most units of one batch. The bound is the anonymous GitHub API budget of
# one signing run (60 requests an hour for one address; the signing runtime
# holds no token). One admission of ``k`` units reads ``11 + 2k`` times with
# one page per list (two content reads per unit); a revalidation reads 4
# times. One run admits twice (preflight, root provisioner) and revalidates
# three times (before validation, before signing, before publication):
#   2 x (11 + 2k) + 3 x 4 = 34 + 4k <= 60 gives k <= 6.
# A single-unit promotion costs 38 of the 60. A larger batch needs fewer or
# authenticated reads first, in a reviewed change of this constant.
# A run that reads its review records takes one read more: 35 + 4k (59 for
# six units). These are the counts of a run in which no read slept. An
# admission in which a read slept (a short retry, or the preflight's wait for
# the reset) is read again from its first read: 11 + 2k more reads. The
# preflight waits for the reset when its last read left fewer than the reads
# of the rest of the job (``reads_after_preflight``): 23 + 2k, or 24 + 2k
# when the run reads its review records.
# The preflight may also read a run object that is not yet complete up to
# ``_RUN_REREAD_MAX_READS`` more times (below). Those reads come from the
# preflight's own budget; the reserve is decided after them.
# When the preflight and the review-record reader read with the job's token
# (``read_token``, see the module docstring), the anonymous reads of a run
# are one budget read of the preflight, the root provisioner's 11 + 2k and
# the revalidations' 12: 24 + 2k (26 for one unit, 36 for six); the
# preflight's re-reads of the run object then use the token too. The reserve
# then still counts the review-record read (24 + 2k): one read too many,
# which only makes the preflight wait sooner. The limit of 6 units stays the
# bound of a run without the token.
# ``tests/test_multi_unit_promotion_admission.py`` pins the arithmetic.
# A cut list replaces the two tree reads with at most 26 per admission.
# With the job token, six units then cost at most 34 + 26 = 60 anonymous
# reads. Without it even the usual three extra reads per pass exceed 60
# for six units. Reserve the same extra reads for the provisioner's pass.
MAX_PROMOTION_UNITS: Final[int] = 6
ANONYMOUS_REQUESTS_PER_HOUR: Final = 60
BATCH_SCHEMA: Final = "axiom-encode/live-reviewed-pr-batch-admission/v1"
# The root provisioner reads at most this many bytes of a selector file.
MAX_SELECTOR_BYTES: Final = 4096


class AdmissionError(ValueError):
    """The requested candidate has no current authorization."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise AdmissionError("GitHub admission requests must not redirect")


# --- Bounded retry of one read ------------------------------------------------
#
# One read is repeated only for a short rate limit or a transient server
# answer. Such an answer says nothing about the candidate.
#   - 429;
#   - 403 with ``X-RateLimit-Remaining: 0`` TOGETHER with "rate limit" in
#     the reason or the error body (the primary limit); or 403 with a
#     ``Retry-After`` header of ASCII digits TOGETHER with
#     ``X-RateLimit-Remaining: 0`` or with the words "secondary rate limit"
#     in the reason or the error body (the secondary limit as GitHub
#     documents it). ``Remaining: 0`` alone, the words alone, or
#     ``Retry-After`` alone is not a rate limit here: that 403 is raised at
#     once, as every policy 403. A permission answer that carries a
#     ``Retry-After`` is therefore never read again;
#   - 500, 502, 503 and 504.
# Every other answer and every non-HTTP failure (timeout, connection error,
# redirect refusal) is raised at once as before.
#
# The wait is ``Retry-After``; else the distance from the answer's ``Date``
# (the local clock when it is absent) to ``X-RateLimit-Reset`` plus
# ``_RETRY_RESET_MARGIN_SECONDS``; else an exponential backoff. A small random
# jitter is added so parallel runs do not all return at one instant.
#
# Bounds: ``_RETRY_MAX_ATTEMPTS`` attempts and ``_RETRY_MAX_TOTAL_WAIT_SECONDS``
# of sleep for one read, and ``_RETRY_MAX_PROCESS_WAIT_SECONDS`` of sleep for
# all reads of one process (far below the 360-minute job limit). A wait that
# does not fit a bound is not started. These bounds do NOT wait out the
# anonymous hourly limit: its reset is waited for only once, and only inside
# a decision that can start over (see "One wait for the stated reset" below).
# Everywhere else a reset further away than the bound fails the read at once,
# as before. After the last attempt the HTTP error is raised with its
# status, headers and body, so the read still fails closed. A retry repeats
# the same request and only a 200 answer is ever used: no check is skipped
# and no earlier answer is kept.
#
# Every rate-limit or 5xx answer, and every 403 that is raised at once, writes
# one line to stderr with the decision
# and the rate-limit headers, so a failed run shows how far the reset was.
_RETRY_MAX_ATTEMPTS: Final = 4
_RETRY_MAX_TOTAL_WAIT_SECONDS: Final = 300.0
_RETRY_MAX_PROCESS_WAIT_SECONDS: Final = 900.0
_RETRY_BASE_BACKOFF_SECONDS: Final = 2.0
_RETRY_RESET_MARGIN_SECONDS: Final = 3.0
_RETRY_MAX_JITTER_SECONDS: Final = 1.0
_RETRY_SERVER_STATUSES: Final = frozenset({500, 502, 503, 504})
_RETRY_ERROR_BODY_BYTES: Final = 64 * 1024
_RETRY_LOGGED_HEADERS: Final = (
    "X-RateLimit-Limit",
    "X-RateLimit-Remaining",
    "X-RateLimit-Reset",
    "X-RateLimit-Used",
    "Retry-After",
    "Date",
    "X-GitHub-Request-Id",
)
# A revalidation whose reads slept longer than this in total is run once more
# from the start, so its reads describe one moment (``revalidate_admission``).
_REVALIDATION_RESTART_WAIT_SECONDS: Final = 5.0
# Seconds this process has slept between attempts, over all reads, are kept
# in ``_reset_waits.waited`` (below): one count for every loaded copy.

# --- One wait for the stated reset of the primary limit -----------------------
#
# Reads without a token (all reads except those of the preflight and the
# review-record reader when their step passes the job's token, see the module
# docstring) use the anonymous budget of the runner address: 60 requests an
# hour, shared with every other user of that address.
# When the budget is used up the answer states its reset, at most one hour
# away. Inside a decision that can start over (``_read_at_one_moment``) AND
# that its caller opened with ``may_wait_for_reset`` such an answer is waited
# for, once. Only the preflight of a signing job opens its admission that way
# (``scripts/prepare_reviewed_pr_promotion.py``): the root provisioner, the
# review-record reader, the revalidations of the promotion command and the
# publication recheck never wait for the reset. So ONE JOB waits for the reset
# at most once, before any signing step, never while a signing key is held and
# never after a signed commit exists. Everywhere else a used-up budget fails
# the read at once, as before this wait existed.
#   - the answer must be the PRIMARY limit: a rate-limit answer by the rule
#     above, with no ``Retry-After`` header at all, with
#     ``X-RateLimit-Remaining: 0`` and with a numeric ``X-RateLimit-Reset``,
#     and without the words "secondary rate limit" in the reason or in the
#     body of a 403 (the body of a 429 is not read). The words "rate limit"
#     are matched anywhere in a 403 body, as above;
#   - an ordinary retry comes first: a wait (to the reset plus
#     ``_RETRY_RESET_MARGIN_SECONDS``) that fits the bounds above, of one read
#     and of the process, is the retry of that read, as before, while the
#     read has attempts left;
#   - a wait that does not fit them is the wait for the reset: the distance
#     from the answer's ``Date`` (the local clock when it is absent) to the
#     reset, plus ``_RESET_WAIT_MARGIN_SECONDS`` and the jitter. It is started
#     only when it is at most ``_RESET_WAIT_MAX_SECONDS``; a reset further
#     away fails at once. It does not need an attempt of the read: the read
#     is not repeated, the decision starts over, so a primary-limit answer on
#     the last attempt of a read (after 5xx answers) is still waited for;
#   - the answer's clock must be usable: a ``Date`` that differs from the
#     local clock by more than ``_RESET_WAIT_MAX_CLOCK_SKEW_SECONDS``, or a
#     reset that lies further than that before the answer's own ``Date``,
#     fails at once. No wait is computed from such an answer;
#   - one such wait for one process. After it, every primary-limit answer in
#     this process is raised at once, whatever its reset: the reset is never
#     waited for a second time;
#   - after the wait the read is NOT repeated here. ``_ReadsRestart`` is
#     raised instead, and the decision takes all of its reads again from the
#     first one, so no decision holds a read from before the wait.
# Outside such a decision (a caller that reads ``github_json`` directly, a
# decision opened without ``may_wait_for_reset``, or a read on another thread
# than the decision's) the reset is not waited for. In a process that has not
# waited, such a read behaves as before; after the wait its primary-limit
# answers fail at once too.
#
# The preflight also waits BEFORE the budget is used up when its admission
# passed but the budget left is too small for the reads the rest of the job
# still takes (``reserve_reads``; ``reads_after_preflight``: ``23 + 2k``, and
# one more when the run reads its review records, plus the tree reads
# beyond two for the provisioner to repeat this walk): it waits for the
# stated reset, as the one wait of the job, and takes its admission again.
# The later processes then start with a fresh budget instead of failing in
# the middle of the job. The budget headers decide only whether to wait: the
# admission is always decided by reads taken after the wait.
#
# One process therefore sleeps at most ``_RESET_WAIT_MAX_SECONDS`` plus
# ``_RETRY_MAX_PROCESS_WAIT_SECONDS`` (80 minutes), and only the preflight
# reaches that. One signing job has five reading processes (preflight,
# review-record reader, root provisioner, promotion command, publication
# recheck): it sleeps at most 3900 + 5 x 900 = 8400 seconds (140 minutes) of
# its 360-minute limit, and at most 900 seconds of that in any one later
# process. ``tests/test_admission_reset_wait.py`` pins the arithmetic.
# The preflight's re-reads of a run object that is not yet complete (below)
# sleep inside the same 900 seconds of that process.
_RESET_WAIT_MAX_SECONDS: Final = 3900.0
_RESET_WAIT_MARGIN_SECONDS: Final = 10.0
_RESET_WAIT_MAX_CLOCK_SKEW_SECONDS: Final = 300.0
# The reading processes of one signing job, for the bound above.
SIGNING_JOB_READING_PROCESSES: Final = 5
# The most passes of one decision: the first, one after a wait for the reset,
# and (a revalidation only) one after a pass whose short retries waited.
_ONE_MOMENT_MAX_PASSES: Final = 3

# --- A run object that is not yet complete -----------------------------------
#
# The first read of an admission is the live signing run. It binds the
# admission to that run: id, event, workflow path, branch ``main``, status
# ``in_progress``, a 40-hex head commit and the triggering actor. A refusal
# names every condition that failed, with the expected and the observed value
# (the fields of a workflow run object are public).
#
# An anonymous read can answer with an object that is behind the run: a status
# from before ``in_progress`` (``_RUN_STATUSES_BEFORE_IN_PROGRESS``) or a field
# that is absent or null. Only in the preflight of a signing job (the decision
# opened with ``may_wait_for_reset``), and only when EVERY failed condition is
# of that kind, the run object is read again, at most
# ``_RUN_REREAD_MAX_READS`` more times in one process, after
# ``_RETRY_BASE_BACKOFF_SECONDS`` x 2^n plus the jitter (2, 4 and 8 seconds,
# at most 17 seconds in all). These sleeps share the process's
# ``_RETRY_MAX_PROCESS_WAIT_SECONDS`` with the short retries
# (``_short_sleep_seconds``), so the job bound above is unchanged. A present
# value that differs (id, event, path,
# branch, a head commit that is not 40 hex, the actor, a ``completed`` or an
# unknown status, an actor that is not an object) refuses at once, as before.
# After the last re-read the refusal is the same per-field refusal.
#
# Only the run object is read again, before any other read of the pass, and
# only the newest answer is kept: no read from before the wait is held. The
# re-reads are not short retries of ``_read_bounded`` and do not count in
# ``waited``. Each costs one request (anonymous, or with the job's token when
# the preflight reads with one); the preflight's reserve
# (``reads_after_preflight``) is decided after them, from the budget its last
# read left. The root provisioner and the revalidations do not read again: the
# budget of the rest of the job does not hold extra reads.
_RUN_STATUSES_BEFORE_IN_PROGRESS: Final = frozenset(
    {"requested", "queued", "pending", "waiting"}
)
_RUN_REREAD_MAX_READS: Final = 3
_RUN_EXPECTED_PATH: Final = ".github/workflows/targeted-signed-reencode.yml"
_RUN_OBSERVED_TEXT_CHARS: Final = 80

# ``started``: waits for the reset this process has started. ``thread``: the
# thread of the decision that is reading and can start over, else None.
# ``waited``: seconds of short retries this process has slept.
# ``run_rereads``: re-reads of a run object that is not yet complete this
# process has started. ``lock`` guards all four. They are kept in one place
# for the whole process: this
# file can be loaded more than once (as the package module and by path), and
# every copy must see the same counts and the same open decision.
#
# One decision at a time, on one thread: a second decision (on any thread, in
# any loaded copy) while one is open is refused, never queued. No caller uses
# threads; the lock makes the refusal certain if one ever does.
# The holder is an attribute of ``sys``, not an entry of ``sys.modules``: the
# guard bundle must load no module outside the standard library and this
# package, and a registered holder module would be one.
_reset_waits = sys.__dict__.setdefault(
    "_axiom_encode_admission_reset_waits", types.SimpleNamespace()
)
# Each field has its own default: a copy of this file that knows fewer or
# more fields may have created the holder first.
_reset_waits.__dict__.setdefault("started", 0)
_reset_waits.__dict__.setdefault("thread", None)
_reset_waits.__dict__.setdefault("waited", 0.0)
_reset_waits.__dict__.setdefault("run_rereads", 0)
_reset_waits.__dict__.setdefault("lock", threading.RLock())
# True only while a decision of THIS loaded copy that may wait for the reset
# is reading: only the copy that will catch ``_ReadsRestart`` may wait.
_may_wait_for_reset = False
# True only while a decision of THIS loaded copy is reading.
_decision_open = False

# --- The budget at the first and the last read of a decision -----------------
#
# A successful ``github_json`` read keeps the ``X-RateLimit-Remaining`` and
# ``X-RateLimit-Reset`` text of its answer for its own thread (sanitized as in
# the retry log line; nothing when the answer has neither header). An
# admission and a revalidation each write it to stderr after their first read
# and after their last read, so a run log shows the budget the run started
# with and what its last decision left (for a preflight that reads with the
# job's token: the token's budget, then the anonymous budget of its extra
# read). It is a log line only: no
# check reads it. A ``fetch`` that does not go through this copy's
# ``github_json`` keeps nothing, and nothing is written. ``last`` keeps the
# same two headers of the newest read as numbers, with the ``Date`` of that
# answer, only for the preflight's decision to wait for the reset before the
# rest of its job.
_read_budget = threading.local()
_BUDGET_HEADERS: Final = ("X-RateLimit-Remaining", "X-RateLimit-Reset")


def _budget_text(headers: object) -> tuple[str, str] | None:
    """The two budget headers of an answer as log-safe text, or None.

    None when the answer carries neither header.
    """
    values = []
    for name in _BUDGET_HEADERS:
        try:
            value = headers.get(name) if headers is not None else None  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - a log line never fails a read
            value = None
        values.append(
            re.sub(r"[^A-Za-z0-9,:._-]", "_", value.strip())[:64]
            if isinstance(value, str) and value.strip()
            else "-"
        )
    if values == ["-", "-"]:
        return None
    return (values[0], values[1])


def _budget_numbers(headers: object) -> tuple[int | None, int | None]:
    """Remaining requests and reset epoch of an answer; None where not digits.

    Read only to decide whether the preflight waits for the reset before the
    rest of its job (``_reserve_wait_seconds``). No check reads them.
    """
    numbers: list[int | None] = []
    for name in _BUDGET_HEADERS:
        try:
            value = headers.get(name) if headers is not None else None  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - an unreadable header is no number
            value = None
        text = value.strip() if isinstance(value, str) else ""
        numbers.append(int(text) if re.fullmatch(r"[0-9]{1,12}", text) else None)
    return (numbers[0], numbers[1])


def _forget_read_budget() -> None:
    _read_budget.value = None


def _log_read_budget(decision: str, label: str) -> None:
    """One stderr line with the budget of the read just taken, if known."""
    budget = getattr(_read_budget, "value", None)
    _read_budget.value = None
    if budget is None:
        return
    print(
        f"GitHub admission budget at the {label} read of the {decision}: "
        f"x-ratelimit-remaining={budget[0]} x-ratelimit-reset={budget[1]}",
        file=sys.stderr,
    )


_Decision = TypeVar("_Decision")


class _ReadsRestart(BaseException):
    """The reset was waited for: the decision's reads must start over.

    Not an ``Exception``: no handler between the read and the decision may
    take it for a refusal or for a failed read.
    """


def _jitter_seconds() -> float:
    return random.uniform(0.0, _RETRY_MAX_JITTER_SECONDS)


def _short_sleep_seconds() -> float:
    """Seconds of short sleeps this process may have taken, counted high.

    The short retries (``waited``) plus, for each started re-read of a run
    object, the most that re-read can have slept (its backoff and the whole
    jitter). Both share ``_RETRY_MAX_PROCESS_WAIT_SECONDS``.
    """
    used = _reset_waits.run_rereads
    if type(used) is not int or used < 0:
        return math.inf
    return _reset_waits.waited + sum(
        _RETRY_BASE_BACKOFF_SECONDS * 2**n + _RETRY_MAX_JITTER_SECONDS
        for n in range(used)
    )


def _header_text(error: urllib.error.HTTPError, name: str) -> str | None:
    value = error.headers.get(name) if error.headers is not None else None
    return value.strip() if isinstance(value, str) else None


def _header_seconds(error: urllib.error.HTTPError, name: str) -> int | None:
    """A header that is a short run of ASCII digits, or nothing."""
    value = _header_text(error, name)
    if value is None or not re.fullmatch(r"[0-9]{1,12}", value):
        return None
    return int(value)


def _answer_time(error: urllib.error.HTTPError) -> float:
    """The server's ``Date`` as epoch seconds, else the local clock."""
    value = _header_text(error, "Date")
    if value:
        try:
            parsed = email.utils.parsedate_to_datetime(value)
            if parsed.tzinfo is not None:
                return parsed.timestamp()
        except (TypeError, ValueError, OverflowError):
            pass
    return time.time()


def _clock_fits(answered: float) -> bool:
    """Whether an answer's ``Date`` is near the local clock.

    Every wait that is computed from a stated reset needs it: the wait for
    the reset, the short retry to a near reset and the preflight's wait
    before the rest of its job. An answer without a usable ``Date`` has the
    local clock as its time and fits.
    """
    return abs(answered - time.time()) <= _RESET_WAIT_MAX_CLOCK_SKEW_SECONDS


def _response_time(headers: object) -> float | None:
    """The ``Date`` of a 200 answer as epoch seconds, or None when unusable."""
    try:
        value = headers.get("Date") if headers is not None else None  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001 - an unreadable header is no date
        return None
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = email.utils.parsedate_to_datetime(value.strip())
        return parsed.timestamp() if parsed.tzinfo is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def _with_kept_body(
    error: urllib.error.HTTPError,
) -> tuple[urllib.error.HTTPError, bytes]:
    """Read a 403 body once and return an equal error that still holds it."""
    if error.code != 403:
        return error, b""
    try:
        body = error.read(_RETRY_ERROR_BODY_BYTES) or b""
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        # A body that is cut short does not change what the answer is.
        body = b""
    kept = urllib.error.HTTPError(
        error.filename, error.code, error.reason, error.headers, io.BytesIO(body)
    )
    error.close()
    return kept.with_traceback(error.__traceback__), body


def _is_rate_limit_response(error: urllib.error.HTTPError, body: bytes) -> bool:
    if error.code == 429:
        return True
    if error.code != 403:
        return False
    reason = str(error.reason or "").lower()
    used_up = _header_seconds(error, "X-RateLimit-Remaining") == 0
    if _header_seconds(error, "Retry-After") is not None:
        # ``Retry-After`` alone is not a rate limit: a permission 403 may
        # carry one and must not be read again.
        return (
            used_up
            or "secondary rate limit" in reason
            or b"secondary rate limit" in body.lower()
        )
    return used_up and ("rate limit" in reason or b"rate limit" in body.lower())


def _retry_wait_seconds(
    error: urllib.error.HTTPError, body: bytes, attempt: int
) -> float | None:
    """Seconds to wait before the next attempt, or None when not retryable.

    ``math.inf`` when the wait would be the distance to a stated reset and
    the answer's ``Date`` does not fit the local clock: no bound holds it,
    so the read is not retried.
    """
    rate_limited = _is_rate_limit_response(error, body)
    if not rate_limited and error.code not in _RETRY_SERVER_STATUSES:
        return None
    jitter = _jitter_seconds()
    retry_after = _header_seconds(error, "Retry-After")
    if retry_after is not None:
        return max(1, retry_after) + jitter
    if rate_limited:
        reset = _header_seconds(error, "X-RateLimit-Reset")
        if reset is not None:
            answered = _answer_time(error)
            if not _clock_fits(answered):
                # No wait is computed from an answer whose clock disagrees
                # with the runner clock: the read is not retried.
                return math.inf
            distance = max(0.0, reset - answered)
            return distance + _RETRY_RESET_MARGIN_SECONDS + jitter
    return _RETRY_BASE_BACKOFF_SECONDS * 2 ** (attempt - 1) + jitter


def _is_primary_limit(error: urllib.error.HTTPError, body: bytes) -> bool:
    """A rate-limit answer that states a used-up budget and its reset.

    An answer that names the secondary limit is not the primary limit.
    """
    return (
        _is_rate_limit_response(error, body)
        and b"secondary rate limit" not in body.lower()
        and "secondary rate limit" not in str(error.reason or "").lower()
        and (error.headers is None or error.headers.get("Retry-After") is None)
        and _header_seconds(error, "X-RateLimit-Remaining") == 0
        and _header_seconds(error, "X-RateLimit-Reset") is not None
    )


def _reset_wait_seconds(error: urllib.error.HTTPError) -> float | None:
    """Seconds from the answer to its stated reset, with margin and jitter.

    None when the answer's clock is not usable: its ``Date`` is further than
    ``_RESET_WAIT_MAX_CLOCK_SKEW_SECONDS`` from the local clock, or its reset
    lies further than that before its own ``Date``. No wait is computed from
    such an answer.
    """
    reset = _header_seconds(error, "X-RateLimit-Reset")
    if reset is None:
        raise AdmissionError("rate-limit answer states no reset")
    answered = _answer_time(error)
    if (
        not _clock_fits(answered)
        or reset < answered - _RESET_WAIT_MAX_CLOCK_SKEW_SECONDS
    ):
        return None
    distance = max(0.0, reset - answered)
    return distance + _RESET_WAIT_MARGIN_SECONDS + _jitter_seconds()


def _log_retry_decision(
    error: urllib.error.HTTPError, path: str, attempt: int, decision: str
) -> None:
    """One stderr line: status, decision and the rate-limit headers only."""
    fields = []
    for name in _RETRY_LOGGED_HEADERS:
        value = _header_text(error, name)
        # Letters, digits and ``,:._-`` only: no text of a header can form a
        # workflow command or break the line.
        shown = re.sub(r"[^A-Za-z0-9,:._-]", "_", value)[:64] if value else "-"
        fields.append(f"{name.lower()}={shown}")
    print(
        f"GitHub admission read: HTTP {error.code} for {path.split('?', 1)[0]}; "
        f"attempt {attempt} of {_RETRY_MAX_ATTEMPTS}; {decision}; " + " ".join(fields),
        file=sys.stderr,
    )


def _read_bounded(opener: urllib.request.OpenerDirector, request) -> bytes:
    with opener.open(request, timeout=30) as response:
        if response.status != 200:
            raise AdmissionError("GitHub admission query did not succeed")
        raw = response.read(MAX_RESPONSE_BYTES + 1)
        _read_budget.size = len(raw)
        headers = getattr(response, "headers", None)
        _read_budget.value = _budget_text(headers)
        _read_budget.last = (*_budget_numbers(headers), _response_time(headers))
        return raw


# The two token formats a read may send. The first is the older opaque one. The
# second is the stateless installation token (``ghs_APPID_JWT``), which GitHub
# also issues as the workflow token: only there, after ``ghs_``, are dots and
# hyphens allowed. Its characters and its minimum of 36 are GitHub's recommended
# pattern (changelog of 2026-05-15). GitHub gives a length of about 520 that
# varies and states no maximum; the bound of 2,048 characters in all is ours.
_READ_TOKEN_FORMAT = re.compile(
    r"[A-Za-z0-9_]{20,255}|ghs_[A-Za-z0-9._-]{36,2044}", re.ASCII
)


def _read_token_header(token: object) -> dict[str, str]:
    """The ``Authorization`` header for a caller's read token, or none.

    ``None`` or an empty string means an anonymous read. Anything else must
    look like a GitHub token; the refusal does not repeat the value. This is
    a format check of one header value, not a proof of the token: GitHub
    decides that.
    """
    if token is None or token == "":
        return {}
    if not isinstance(token, str) or not _READ_TOKEN_FORMAT.fullmatch(token):
        raise AdmissionError("the admission read token is not a GitHub token")
    return {"Authorization": f"Bearer {token}"}


def github_json(path: str, *, token: str | None = None) -> object:
    """Read a bounded response only from the fixed GitHub API origin.

    Anonymous unless the caller passes ``token`` (the preflight and the
    review-record reader only). Redirects are refused, so the header is
    sent to ``api.github.com`` alone.
    """
    if not path.startswith("/repos/TheAxiomFoundation/") or "#" in path:
        raise AdmissionError("invalid admission API path")
    request = urllib.request.Request(
        "https://api.github.com" + path,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "axiom-encode-reviewed-pr-admission",
            **_read_token_header(token),
        },
    )
    # Ignore environment proxies: the API origin, TLS trust and redirects are
    # not dispatch inputs. HTTP errors/rate limits fail closed, after the
    # bounded retry of a rate-limit or transient server answer (above).
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    waited = 0.0
    attempt = 1
    while True:
        try:
            raw = _read_bounded(opener, request)
            break
        except urllib.error.HTTPError as answer:
            error, body = _with_kept_body(answer)
            wait = _retry_wait_seconds(error, body, attempt)
            primary = wait is not None and _is_primary_limit(error, body)
            fits = wait is not None and (
                waited + wait <= _RETRY_MAX_TOTAL_WAIT_SECONDS
                and _short_sleep_seconds() + wait <= _RETRY_MAX_PROCESS_WAIT_SECONDS
            )
            # A wait for the reset restarts the decision; it is not another
            # attempt of this read, so it does not need one.
            retry_fits = fits and attempt < _RETRY_MAX_ATTEMPTS
            if wait is None:
                decision = (
                    "not a rate limit, not retried" if error.code == 403 else None
                )
            elif primary and _reset_waits.started:
                decision = (
                    "the reset was already waited for once in this process, not retried"
                )
            elif wait == math.inf:
                decision = (
                    "the answer's Date does not fit the local clock, no wait "
                    "is computed from its reset, not retried"
                )
            elif (
                primary
                and not retry_fits
                and _decision_open
                and _may_wait_for_reset
                and _reset_waits.thread == threading.get_ident()
            ):
                reset_wait = _reset_wait_seconds(error)
                if reset_wait is None:
                    decision = (
                        "the answer's Date or reset does not fit the local "
                        "clock, no wait for the reset, not retried"
                    )
                elif reset_wait > _RESET_WAIT_MAX_SECONDS:
                    decision = (
                        f"a wait of {reset_wait:.0f}s for the reset is beyond "
                        f"the bound of {_RESET_WAIT_MAX_SECONDS:.0f}s, not retried"
                    )
                else:
                    _log_retry_decision(
                        error,
                        path,
                        attempt,
                        f"waiting {reset_wait:.0f}s for the stated reset, then "
                        "all reads of the decision start over",
                    )
                    error.close()
                    # Counted before the sleep: an interrupted wait is used up.
                    with _reset_waits.lock:
                        _reset_waits.started += 1
                    time.sleep(reset_wait)
                    raise _ReadsRestart() from None
            elif attempt >= _RETRY_MAX_ATTEMPTS:
                decision = "attempts used up, not retried"
            elif waited + wait > _RETRY_MAX_TOTAL_WAIT_SECONDS:
                decision = (
                    f"a wait of {wait:.0f}s is beyond the bound of one read, "
                    "not retried"
                )
            elif not fits:
                decision = (
                    f"a wait of {wait:.0f}s is beyond the bound of this process, "
                    "not retried"
                )
            else:
                _log_retry_decision(error, path, attempt, f"retry in {wait:.0f}s")
                error.close()
                error = None
            if error is not None:
                if decision is not None:
                    _log_retry_decision(error, path, attempt, decision)
                if error is answer:
                    raise
                raise error from None
        time.sleep(wait)
        waited += wait
        with _reset_waits.lock:
            _reset_waits.waited += wait
        attempt += 1
    if len(raw) > MAX_RESPONSE_BYTES:
        raise AdmissionError("GitHub admission response exceeds its bound")
    return json.loads(raw)


@dataclass(frozen=True)
class PromotionSelector:
    country: str
    pr: int
    head: str
    citation: str
    rulespec_path: str
    branch: str
    actor: str
    run_id: str = ""

    def __post_init__(self):
        if not re.fullmatch(r"[a-z]{2}", self.country):
            raise AdmissionError("invalid country")
        if type(self.pr) is not int or self.pr <= 0:
            raise AdmissionError("invalid candidate PR number")
        if not re.fullmatch(r"[0-9a-f]{40}", self.head):
            raise AdmissionError("candidate head must be an exact commit")
        for value in (self.citation, self.rulespec_path, self.branch):
            if (
                not isinstance(value, str)
                or not value
                or len(value) > 512
                or not re.fullmatch(r"[A-Za-z0-9._/-]+", value)
                or any(part in {"", ".", ".."} for part in value.split("/"))
            ):
                raise AdmissionError("invalid candidate selector path or branch")
        if not re.fullmatch(r"[A-Za-z0-9-]{1,39}", self.actor) and not (
            HARNESS_ADMISSION_ENABLED is True
            and type(self.actor) is str
            and self.actor == HARNESS_ACTOR_LOGIN
        ):
            raise AdmissionError("invalid dispatch actor")
        if not re.fullmatch(r"[1-9][0-9]{0,19}", self.run_id):
            raise AdmissionError("invalid protected workflow run ID")
        if not self.citation.startswith(
            self.country + "/"
        ) and not self.citation.startswith(self.country + "-"):
            raise AdmissionError("citation country differs from candidate country")
        if not self.rulespec_path.endswith(".yaml") or self.rulespec_path.endswith(
            ".test.yaml"
        ):
            raise AdmissionError("candidate must name a primary YAML")

    @property
    def repository(self) -> str:
        return f"TheAxiomFoundation/rulespec-{self.country}"

    @property
    def companion(self) -> str:
        return self.rulespec_path.removesuffix(".yaml") + ".test.yaml"


_BATCH_SELECTOR_FIELDS: Final = frozenset(
    {"country", "pr", "head", "branch", "actor", "run_id", "units"}
)


@dataclass(frozen=True)
class BatchPromotionSelector:
    """One candidate pull request and every unit it carries.

    ``units`` is ``((citation, rulespec_path), ...)`` in strictly ascending
    order of ``rulespec_path``, so no primary is named twice and one batch has
    one selector. Every unit is checked as the selector of a single-unit
    promotion is.
    """

    country: str
    pr: int
    head: str
    branch: str
    actor: str
    units: tuple[tuple[str, str], ...]
    run_id: str = ""

    def __post_init__(self):
        if (
            not isinstance(self.units, tuple)
            or not self.units
            or any(
                not isinstance(unit, tuple)
                or len(unit) != 2
                or not all(isinstance(value, str) for value in unit)
                for unit in self.units
            )
        ):
            raise AdmissionError("batch selector must name at least one unit")
        selectors = self.unit_selectors()
        paths = [unit.rulespec_path for unit in selectors]
        if any(left >= right for left, right in zip(paths, paths[1:])):
            raise AdmissionError(
                "batch units must be in ascending path order and name no primary twice"
            )
        citations = [unit.citation for unit in selectors]
        if len(set(citations)) != len(citations):
            raise AdmissionError("batch units must not name a citation twice")

    def unit_selectors(self) -> tuple[PromotionSelector, ...]:
        """Each unit as the selector of a single-unit promotion of it."""
        return tuple(
            PromotionSelector(
                country=self.country,
                pr=self.pr,
                head=self.head,
                citation=citation,
                rulespec_path=rulespec_path,
                branch=self.branch,
                actor=self.actor,
                run_id=self.run_id,
            )
            for citation, rulespec_path in self.units
        )

    @property
    def repository(self) -> str:
        return f"TheAxiomFoundation/rulespec-{self.country}"

    def payload(self) -> dict:
        """The JSON form: what ``selector_from_payload`` reads back."""
        return {
            "country": self.country,
            "pr": self.pr,
            "head": self.head,
            "branch": self.branch,
            "actor": self.actor,
            "run_id": self.run_id,
            "units": [
                {"citation": citation, "rulespec_path": rulespec_path}
                for citation, rulespec_path in self.units
            ],
        }


def _require_batch_in_force(selector: BatchPromotionSelector) -> None:
    """Refuse a batch while the switch is off, and one over the unit limit."""
    if MULTI_UNIT_PROMOTION_ENABLED is not True:
        raise AdmissionError("multi-unit promotion is switched off")
    limit = MAX_PROMOTION_UNITS
    if type(limit) is not int or len(selector.units) > limit:
        raise AdmissionError(
            f"batch names {len(selector.units)} units; the limit is {limit}"
        )
    if (
        len(json.dumps(selector.payload(), sort_keys=True).encode()) + 1
        > MAX_SELECTOR_BYTES
    ):
        raise AdmissionError("batch selector exceeds the provisioner's size bound")


def _batch_selector_from_payload(payload: dict) -> BatchPromotionSelector:
    if set(payload) != _BATCH_SELECTOR_FIELDS or not isinstance(payload["units"], list):
        raise AdmissionError("batch promotion selector has unexpected fields")
    units = []
    for unit in payload["units"]:
        unit = _object(unit, "batch unit")
        if set(unit) != {"citation", "rulespec_path"}:
            raise AdmissionError("batch unit has unexpected fields")
        units.append((unit["citation"], unit["rulespec_path"]))
    selector = BatchPromotionSelector(
        **{key: value for key, value in payload.items() if key != "units"},
        units=tuple(units),
    )
    _require_batch_in_force(selector)
    return selector


def _object(value: object, label: str) -> dict:
    if not isinstance(value, dict):
        raise AdmissionError(f"GitHub {label} is not an object")
    return value


def _leaf_entries(tree: dict) -> dict[str, dict]:
    """Retain every immutable leaf, including symlinks and submodules."""
    if tree.get("truncated") is not False or not isinstance(tree.get("tree"), list):
        raise AdmissionError("Git tree cannot be inspected completely")
    leaves = {}
    seen = set()
    for entry in tree["tree"]:
        entry = _object(entry, "tree entry")
        path = entry.get("path")
        if (
            not isinstance(path, str)
            or not path
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or path in seen
            or (entry.get("type"), entry.get("mode"))
            not in {
                ("tree", "040000"),
                ("blob", "100644"),
                ("blob", "100755"),
                ("blob", "120000"),
                ("commit", "160000"),
            }
            or not re.fullmatch(r"[0-9a-f]{40}", str(entry.get("sha", "")))
        ):
            raise AdmissionError("invalid or duplicate Git tree entry")
        seen.add(path)
        if entry["type"] != "tree":
            leaves[path] = entry
    return leaves


def _git_blob_id(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


_EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
_MAX_TREE_READS = 26


def _rebuilt_tree_id(children: list[dict]) -> str:
    records = []
    for entry in children:
        try:
            name = entry["path"].rpartition("/")[2].encode("utf-8")
        except UnicodeEncodeError as exc:
            raise AdmissionError("Git name is not UTF-8") from exc
        key = name + (b"/" if entry["type"] == "tree" else b"")
        record = (
            entry["mode"].lstrip("0").encode()
            + b" "
            + name
            + b"\0"
            + bytes.fromhex(entry["sha"])
        )
        records.append((key, record))
    body = b"".join(record for _, record in sorted(records))
    return hashlib.sha1(f"tree {len(body)}\0".encode() + body).hexdigest()


def _proved_folders(
    answer: dict, sha: str, prefix: str, recursive: bool
) -> dict[str, list[dict]]:
    """Verify each listing against its parent, up to the requested id."""
    if answer.get("sha") != sha:
        raise AdmissionError("unexpected Git tree sha")
    try:
        _leaf_entries(answer)
    except TypeError as exc:
        # A JSON array or object in the type or mode field is unhashable.
        raise AdmissionError("invalid Git tree entry") from exc
    ids = {prefix: sha}
    folders: dict[str, list[dict]] = {prefix: []}
    for entry in answer["tree"]:
        if not isinstance(entry["sha"], str) or "\0" in entry["path"]:
            raise AdmissionError("invalid Git tree entry")
        if not recursive and "/" in entry["path"]:
            raise AdmissionError("invalid nested path in one-level tree")
        if recursive and entry["type"] == "tree":
            path = prefix + entry["path"] + "/"
            ids[path] = entry["sha"]
            folders[path] = []
    for entry in answer["tree"]:
        path = prefix + entry["path"]
        parent = path[: path.rfind("/") + 1]
        if parent not in folders:
            raise AdmissionError("Git tree entry lacks a listed parent")
        folders[parent].append(dict(entry, path=path))
    for path, children in folders.items():
        if _rebuilt_tree_id(children) != ids[path]:
            raise AdmissionError("Git tree entries do not rebuild their id")
    return folders


def read_changed_folders(
    fetch: Callable[[str], object],
    root: str,
    base_tree_id: str,
    head_tree_id: str,
    *,
    max_reads: int,
) -> tuple[dict, dict, int]:
    """Return two listings for comparison only and the number of API reads.

    A path absent from these lists may still exist under an equal folder.
    """
    reads = opened = 0
    output = ([], [])
    # If only one recursive answer is cut, retain the other side's proven
    # listings. Descend in lockstep so equal folders stay opaque on both sides.
    cached = ({}, {})

    def read(sha: str, prefix: str, recursive: bool) -> dict | None:
        nonlocal reads, opened
        if reads >= max_reads:
            raise AdmissionError("Git tree read limit exceeded")
        reads += 1
        suffix = "?recursive=1" if recursive else ""
        answer = _object(fetch(f"{root}/git/trees/{sha}{suffix}"), "Git tree")
        if answer.get("truncated") is True:
            if recursive:
                return None
            raise AdmissionError("one-level Git tree truncated")
        if answer.get("truncated") is not False:
            raise AdmissionError("invalid Git tree truncated flag")
        folders = _proved_folders(answer, sha, prefix, recursive)
        opened += len(folders)
        return folders

    pending = [("", base_tree_id, head_tree_id)]
    while pending:
        prefix, base, head = pending.pop()
        children = ({}, {})
        for side, sha in enumerate((base, head)):
            if sha is None or sha == _EMPTY_TREE:
                continue
            if prefix not in cached[side]:
                folders = read(sha, prefix, True) if prefix else None
                if folders is None:
                    folders = read(sha, prefix, False)
                cached[side].update(folders)
            entries = cached[side].pop(prefix)
            output[side].extend(entries)
            children[side].update(
                (e["path"], e["sha"]) for e in entries if e["type"] == "tree"
            )
        left, right = children
        for path in sorted(left.keys() | right.keys(), reverse=True):
            child = path + "/"
            # Include all descendants when both complete answers already
            # supplied them, even if the corresponding child ids match.
            if left.get(path) != right.get(path) or (
                child in cached[0] and child in cached[1]
            ):
                pending.append((child, left.get(path), right.get(path)))
    print(f"GitHub tree walk: {reads} reads, {opened} opened folders", file=sys.stderr)
    return (
        {"truncated": False, "tree": output[0]},
        {"truncated": False, "tree": output[1]},
        reads,
    )


def _comparison_tree_id(item: dict) -> str:
    commit = _object(item.get("commit"), "comparison commit")
    sha = _object(commit.get("tree"), "comparison tree").get("sha")
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha):
        raise AdmissionError("invalid comparison tree id")
    return sha


def _walk_comparison(
    fetch: Callable[[str], object], root: str, comparison: dict, head: str, spent: int
) -> tuple[dict, dict]:
    commits = comparison.get("commits")
    if not isinstance(commits, list):
        raise AdmissionError("missing comparison commits")
    matches = [c for c in commits if isinstance(c, dict) and c.get("sha") == head]
    if len(matches) != 1:
        raise AdmissionError("missing or ambiguous comparison head")
    base_tree, head_tree, reads = read_changed_folders(
        fetch,
        root,
        _comparison_tree_id(comparison["merge_base_commit"]),
        _comparison_tree_id(matches[0]),
        max_reads=_MAX_TREE_READS - spent,
    )
    _read_budget.extra_tree_reads = spent + reads - 2
    return base_tree, head_tree


def _whole_tree(
    fetch: Callable[[str], object], root: str, commit: str, side: str
) -> dict | None:
    """Return None only for an explicitly cut listing."""
    _read_budget.size = None
    answer = _object(fetch(f"{root}/git/trees/{commit}?recursive=1"), f"{side} tree")
    entries = answer.get("tree")
    count = len(entries) if isinstance(entries, list) else 0
    size = _read_budget.size
    warning = count >= 90_000 or (size is not None and size >= 6_000_000)
    # GitHub identifies a listing by sha. Keep the quiet contract of
    # minimal providers that supply only entries and a completeness flag,
    # except that warnings and cut listings are always reported.
    if "sha" in answer or warning or answer.get("truncated") is True:
        print(
            ("warning: " if warning else "")
            + f"GitHub {side} tree: {count} entries"
            + (f", {size} bytes" if size is not None else "")
            + " (limits: 100000 entries, 7000000 bytes)",
            file=sys.stderr,
        )
    if answer.get("truncated") is True:
        return None
    if answer.get("truncated") is not False or not isinstance(entries, list):
        raise AdmissionError(f"{side} tree cannot be inspected completely")
    return answer


def _require_immutable_delta(
    base_tree: dict, head_tree: dict, files: list[dict], comparison: dict
) -> dict[str, dict]:
    base_entries = _leaf_entries(base_tree)
    head_entries = _leaf_entries(head_tree)
    delta = {}
    for path in base_entries.keys() | head_entries.keys():
        old, new = base_entries.get(path), head_entries.get(path)

        def identity(entry):
            return (
                None if entry is None else (entry["type"], entry["mode"], entry["sha"])
            )

        if identity(old) != identity(new):
            delta[path] = (
                "added" if old is None else "removed" if new is None else "modified"
            )
            if new is not None and (new["type"] != "blob" or new["mode"] != "100644"):
                raise AdmissionError("changed candidate file is not a regular blob")
    # PR files can race or contradict an immutable comparison. Neither can
    # substitute a permitted index for a workflow changed at the approved SHA.
    for evidence in (files, comparison.get("files")):
        if not isinstance(evidence, list):
            raise AdmissionError("immutable comparison lacks its file delta")
        observed = {}
        for item in evidence:
            item = _object(item, "changed file")
            path = item.get("filename")
            if not isinstance(path, str) or path in observed:
                raise AdmissionError("invalid or duplicate changed file")
            observed[path] = item.get("status")
        if observed != delta:
            raise AdmissionError(
                "file scope differs from complete immutable tree delta"
            )
    return head_entries


# The command that binds an existing candidate (docs/reviewed-pr-promotion.md).
SOURCE_PIN_COMMAND: Final = (
    "axiom-encode bind-source-verification --repo <rulespec checkout> "
    "--citation <citation> --corpus-path <corpus checkout>"
)
_BARE_KEY = re.compile(r"([A-Za-z_][A-Za-z0-9_]*):(?: +(.*))?")
_PIN_PLAIN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@+-]*")
_PIN_VALUE = re.compile(
    r"""(?:(?P<plain>[^\s'"#][^\s#]*)|'(?P<single>[^'\\]*)'|"(?P<double>[^"\\]*)")"""
    r"""(?: +#.*)?"""
)
_BLOCK_SCALAR = re.compile(r"[|>](?:[+-][1-9]?|[1-9][+-]?)?(?: +#.*)?")
_TRAILER = re.compile(r" *(?: #.*)?")
# A value that starts with one of these is an anchor, an alias, a tag or
# reserved; the reader does not follow any of them.
_UNREAD_STARTS = "&*!%@`"
# Unquoted text that some YAML 1.1 or 1.2 reader takes for a number, a
# boolean or null: digits with signs, dots, exponents, underscores, radix
# prefixes or sexagesimal colons, and the reserved words.
_NUMBER_LIKE = re.compile(r"[-+]?(?:0[xXoObB][0-9A-Fa-f_]*|[.0-9][-+.0-9eE_:]*)")
_RESERVED_WORDS = frozenset(
    "true false yes no on off y n null nil none ~ .inf .nan inf nan".split()
)


def plain_scalar_is_string(value: str) -> bool:
    """Whether every YAML reader loads this unquoted text as this string."""
    return (
        _PIN_PLAIN.fullmatch(value) is not None
        and _NUMBER_LIKE.fullmatch(value) is None
        and value.lower().lstrip("-+") not in _RESERVED_WORDS
    )


def _pin_refusal(detail: str) -> AdmissionError:
    error = AdmissionError(
        f"candidate module is not bound to its source: {detail}. "
        "`module.source_verification` must be in the plain block form with "
        "`corpus_citation_path` and `source_sha256`. Run "
        f"`{SOURCE_PIN_COMMAND}` on the candidate branch (rewrite the block by "
        "hand if the command refuses its shape), push the change and dispatch "
        "the new head"
    )
    error.detail = detail  # type: ignore[attr-defined]
    return error


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _after_quote(text: str, quote: str, start: int) -> str | None:
    """The text after the quote that closes at or after ``start``, or ``None``."""
    index = start
    while index < len(text):
        char = text[index]
        if quote == '"' and char == "\\":
            index += 2
        elif char != quote:
            index += 1
        elif quote == "'" and text.startswith("''", index):
            index += 2
        else:
            return text[index + 1 :]
    return None


def _split_key(text: str) -> tuple[str | None, str]:
    """``(key, value)`` of a block-mapping line, or ``(None, text)`` for a scalar."""
    if text[:1] in ('"', "'"):
        rest = _after_quote(text, text[0], 1)
        if rest is None or not rest.lstrip(" ").startswith(":"):
            return None, text
        key, tail = text[: len(text) - len(rest)], rest.lstrip(" ")[1:]
    else:
        match = re.search(r":(?= |$)", text)
        if match is None:
            return None, text
        key, tail = text[: match.start()], text[match.end() :]
    if tail and not tail.startswith(" "):
        return None, text
    return key, tail.strip(" ")


def _module_block(lines: list[str]) -> tuple[list[tuple[int, int, str]], int]:
    """Lex the file through the end of the top-level ``module`` block.

    Returns the structural lines of the block as ``(index, indent, content)``
    and the index of the first line after the block. A structural line starts
    a mapping entry, a sequence item or a scalar. Lines inside a block scalar,
    or inside a quoted or plain scalar that continues over lines, are not
    structural: YAML reads no key from them. A shape this lexer does not
    follow refuses.
    """
    in_module = False
    block: list[tuple[int, int, str]] = []
    quote: str | None = None
    scalar_base: int | None = None  # block scalar: content is indented past it
    plain_base: int | None = None  # plain scalar: continues when indented past it
    started = False
    for index, line in enumerate(lines):
        if quote is not None:
            rest = _after_quote(line, quote, 0)
            if rest is None:
                continue
            quote = None
            if _TRAILER.fullmatch(rest) is None:
                raise _pin_refusal(
                    "a quoted scalar over several lines is a key or has text after it"
                )
            continue
        if not line.strip(" "):
            continue
        indent = _indent(line)
        content = line[indent:]
        if scalar_base is not None:
            if indent > scalar_base:
                continue
            scalar_base = None
        if content.startswith("#"):
            continue
        if plain_base is not None and indent > plain_base:
            continue
        plain_base = None
        if not started and indent:
            raise _pin_refusal("the first line of the mapping is indented")
        started = True
        if indent == 0:
            if in_module:
                return block, index
            if _BARE_KEY.fullmatch(content) is None and not content.startswith("- "):
                raise _pin_refusal(
                    "a top-level line is not a plain `name:` key or a list item"
                )
            if content.split(":", 1)[0] == "module":
                if content.rstrip(" ") != "module:":
                    raise _pin_refusal("`module:` is not a plain block mapping")
                in_module = True
                continue
        elif in_module:
            block.append((index, indent, content))
        # The column a continuation or block scalar content must pass.
        base, text = indent - 1, content
        while text == "-" or text.startswith("- "):
            rest = text[1:].lstrip(" ")
            base = indent + len(content) - len(text)
            text = rest
        key, value = _split_key(text)
        if key is not None:
            base = indent + len(content) - len(text)
            if key[:1] in "?[{" + _UNREAD_STARTS:
                raise _pin_refusal("a key uses a tag, an anchor or a complex form")
        elif text == "?" or text.startswith("? "):
            raise _pin_refusal("a complex `? key` mapping")
        if not value:
            continue
        first = value[0]
        if first in ('"', "'"):
            rest = _after_quote(value, first, 1)
            if rest is None:
                quote = first
            elif _TRAILER.fullmatch(rest) is None:
                raise _pin_refusal("text follows a quoted scalar on its line")
        elif first in "|>":
            if _BLOCK_SCALAR.fullmatch(value) is None:
                raise _pin_refusal("a block scalar header this reader does not read")
            scalar_base = base
        elif first in "[{":
            opened = sum(value.count(char) for char in "[{")
            closed = sum(value.count(char) for char in "]}")
            if opened != closed or '"' in value or "'" in value:
                raise _pin_refusal(
                    "a flow collection that has quotes or continues over lines"
                )
        elif first in _UNREAD_STARTS:
            raise _pin_refusal("a value uses an anchor, an alias or a tag")
        else:
            plain_base = base
    if quote is not None:
        raise _pin_refusal("a quoted scalar is not closed")
    if not in_module:
        raise _pin_refusal("the file has no top-level plain block `module:` mapping")
    return block, len(lines)


def read_candidate_source_pin(raw: bytes) -> tuple[str | None, str | None]:
    """Read ``module.source_verification`` by a strict line read; no YAML parser.

    Returns ``(corpus_citation_path, source_sha256)``; a missing key is
    ``None``. Standard library only: this module also runs where the encoder
    package and PyYAML are absent. It accepts one shape, the plain block form
    that the encoder and ``bind-source-verification`` write::

        module:
          source_verification:
            corpus_citation_path: <path>
            source_sha256: <64 hex>

    The rule is positive. Every top-level line is a plain ``name:`` key or a
    list item, and ``module:`` occurs once. Every key directly under ``module``
    is a plain ``name:`` key, and ``source_verification:`` occurs once among
    them. Every entry of the block is one ``name: value`` line with a one-line
    plain or quoted value, and no name repeats. Through the end of the
    ``module`` block the reader follows block scalars and quoted or plain
    scalars that continue over lines, so text inside them is not read as a
    key. Every other shape refuses: a quoted, tagged, anchored or complex key,
    a merge key, an alias, flow style on these mappings, a flow collection
    with quotes, tab indentation, a document marker, a byte order mark, a line
    break other than LF or CRLF, an unquoted value that a YAML reader could
    take for a number. A refusal is not a claim that the YAML is wrong; it
    means this reader will not vouch for it.

    This is an early refusal, not the binding proof. It does not know the
    corpus. The protected job still parses the module with a YAML parser and
    compares the pin with the resolver's attestation before it signs.
    """
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _pin_refusal("the module is not UTF-8") from None
    lines = [line.removesuffix("\r") for line in text.split("\n")]
    if any(mark in line for line in lines for mark in "\r\x85\u2028\u2029"):
        raise _pin_refusal("the module uses a line break other than LF or CRLF")
    if text.startswith("\ufeff") or any(
        line.startswith(("---", "...", "%")) for line in lines
    ):
        raise _pin_refusal(
            "the module has a byte order mark, a directive or a document marker"
        )
    if any(line.lstrip(" ").startswith("\t") for line in lines):
        raise _pin_refusal("a line of the file is indented with tabs")
    block, after = _module_block(lines)
    for line in lines[after:]:
        # Past the module block only top-level keys matter: a second `module`
        # key, in any spelling, would replace the block that is read here.
        if not line or line.startswith((" ", "#", "- ")):
            continue
        match = _BARE_KEY.fullmatch(line)
        if match is None or match.group(1) == "module":
            raise _pin_refusal(
                "a top-level line is not a plain `name:` key or a list item, or "
                "`module` occurs twice"
            )
    if not block:
        raise _pin_refusal("`module` is empty")
    key_indent = block[0][1]
    if any(indent < key_indent for _index, indent, _content in block):
        raise _pin_refusal("`module` keys are not indented evenly")
    keys = [
        (index, content) for index, indent, content in block if indent == key_indent
    ]
    # A list item at the key column belongs to the key above it; it is no key.
    keys = [(index, content) for index, content in keys if not content.startswith("- ")]
    names = []
    for _index, content in keys:
        match = _BARE_KEY.fullmatch(content)
        if match is None:
            raise _pin_refusal(
                "a key directly under `module` is not a plain `name:` key (it is "
                "quoted, tagged, anchored, a merge key or flow style)"
            )
        names.append(match.group(1))
    if "source_verification" not in names:
        raise _pin_refusal("the module has no `module.source_verification` block")
    position = names.index("source_verification")
    header, header_content = keys[position]
    if (
        names.count("source_verification") != 1
        or header_content.rstrip(" ") != "source_verification:"
    ):
        raise _pin_refusal(
            "`module.source_verification` is not a single plain block mapping"
        )
    end = keys[position + 1][0] if position + 1 < len(keys) else after
    entries = [
        line
        for line in lines[header + 1 : end]
        if line.strip(" ") and not line.strip(" ").startswith("#")
    ]
    if not entries:
        raise _pin_refusal("`module.source_verification` is empty")
    entry_indent = _indent(entries[0])
    values: dict[str, str] = {}
    for line in entries:
        match = (
            _BARE_KEY.fullmatch(line[entry_indent:].rstrip(" "))
            if _indent(line) == entry_indent and entry_indent > key_indent
            else None
        )
        value = _PIN_VALUE.fullmatch(match.group(2) or "") if match else None
        if match is None or value is None or match.group(1) in values:
            raise _pin_refusal(
                "`module.source_verification` is not in the plain block form "
                "(one `key: value` line per entry, no duplicate key)"
            )
        plain = value.group("plain")
        if (
            plain is not None
            and match.group(1) in ("corpus_citation_path", "source_sha256")
            and not plain_scalar_is_string(plain)
        ):
            raise _pin_refusal(
                "a `module.source_verification` value is not a plain string "
                "(quote a value that a YAML reader could take for a number)"
            )
        values[match.group(1)] = next(
            group
            for group in value.group("plain", "single", "double")
            if group is not None
        )
    return values.get("corpus_citation_path"), values.get("source_sha256")


def require_candidate_source_pin(raw: bytes, citation: str) -> None:
    """Refuse a candidate primary that a promotion could not bind to its source.

    The module must name the promotion's citation and carry a 64-character
    lowercase hex ``source_sha256``. Whether that pin is the right one is
    decided later, by the protected binding check against the corpus.
    """
    path, pin = read_candidate_source_pin(raw)
    if path != citation:
        raise _pin_refusal(
            "`module.source_verification.corpus_citation_path` is missing or is "
            "not the promotion citation"
        )
    if pin is None or re.fullmatch(r"[0-9a-f]{64}", pin) is None:
        raise _pin_refusal(
            "`module.source_verification.source_sha256` is missing or is not 64 "
            "lowercase hex characters"
        )


def selector_from_payload(
    value: object,
) -> PromotionSelector | BatchPromotionSelector:
    payload = _object(value, "promotion selector")
    if MULTI_UNIT_PROMOTION_ENABLED is True and "units" in payload:
        return _batch_selector_from_payload(payload)
    if set(payload) != set(PromotionSelector.__dataclass_fields__):
        raise AdmissionError("promotion selector has unexpected fields")
    return PromotionSelector(**payload)


def _admission_basis() -> str:
    """The basis the policy in force admits. Only exactly ``False`` drops the approval."""
    return (
        BASIS_OWNER_DISPATCH
        if OWNER_APPROVAL_REQUIRED is False
        else BASIS_OWNER_APPROVAL
    )


# The environment whose secrets a signing job may take. Every run signs in
# the reviewed environment, except a harness run while the switch is on.
REVIEWED_SIGNING_ENVIRONMENT: Final = "production-signing"
# No required reviewer, branch ``main`` only, named by no earlier revision of
# the workflow (docs/automatic-promotion-signing.md, activation checklist).
HARNESS_SIGNING_ENVIRONMENT: Final = "apply-signing"


def signing_environment_name(
    *, actor: object, run_attempt: object, queue_id: object, promotion: object
) -> str:
    """The environment of one signing run: the reviewed one unless all hold.

    The automatic environment is named only when the switch is exactly
    ``True``, the run's actor is the Actions bot, this is attempt 1, the run
    is not a queue dispatch (``queue_id`` is the empty text) and it is a
    reviewed-candidate promotion (``promotion`` is exactly ``True``). Every
    other value, of any type, gives the reviewed environment. Naming the
    environment admits nothing: the admission still decides inside the run.

    No workflow calls this yet; the signing job names the reviewed
    environment as a literal.
    """
    if (
        HARNESS_ADMISSION_ENABLED is True
        and type(actor) is str
        and actor == HARNESS_ACTOR_LOGIN
        and type(run_attempt) is int
        and run_attempt == 1
        and type(queue_id) is str
        and queue_id == ""
        and promotion is True
    ):
        return HARNESS_SIGNING_ENVIRONMENT
    return REVIEWED_SIGNING_ENVIRONMENT


def _harness_selected(selector: PromotionSelector | BatchPromotionSelector) -> bool:
    """Whether this selector asks for the harness basis. Always False when off."""
    return HARNESS_ADMISSION_ENABLED is True and selector.actor == HARNESS_ACTOR_LOGIN


def _basis_evidence_field(basis: object) -> str | None:
    """The evidence field of a basis that exists under the switches in force."""
    if isinstance(basis, str) and basis in _BASIS_EVIDENCE_FIELD:
        return _BASIS_EVIDENCE_FIELD[basis]
    if HARNESS_ADMISSION_ENABLED is True and basis == BASIS_HARNESS:
        return HARNESS_EVIDENCE_FIELD
    return None


def _harness_run(run: dict) -> dict:
    """The live run as one first-attempt run of the Actions bot, or refuse.

    Both accounts of the run must be the bot: ``actor``, whose dispatch chose
    the inputs, and ``triggering_actor``, who started this attempt. A re-run
    by any account is a later attempt and refuses.
    """
    for field in ("actor", "triggering_actor"):
        account = _object(run.get(field), "run " + field)
        if (
            type(account.get("id")) is not int
            or account["id"] != HARNESS_ACTOR_ID
            or account.get("login") != HARNESS_ACTOR_LOGIN
            or account.get("type") != "Bot"
        ):
            raise AdmissionError("harness run was not started by the Actions bot")
    attempt = run.get("run_attempt")
    if type(attempt) is not int or attempt != 1:
        raise AdmissionError("harness run is not the first attempt")
    return {"actor_id": HARNESS_ACTOR_ID, "run_attempt": 1}


@dataclass(frozen=True)
class HarnessContext:
    """The facts of a harness admission that are not reads of the candidate.

    The caller that provisions the signing run supplies them. Without a
    context they are unread and the gate refuses.
    """

    # The encoder main head is covered by a version bump (exactly ``True``).
    encoder_head_versioned: object = None
    # The version of the signing encoder.
    signing_encoder_version: object = None
    # Signing runs already started for this head by the automatic lane.
    prior_dispatches: object = None
    # Numbers of the pull requests that change the corpus pin, and of those
    # that hold a signed unit (``auto_promotion_facts.read_landing_state``).
    corpus_pin_pull_requests: object = None
    signed_pull_requests: object = None


def _harness_decision(
    selector: PromotionSelector | BatchPromotionSelector,
    units: tuple[PromotionSelector, ...],
    context: HarnessContext | None,
    fetch: Callable[[str], object],
    gate: object,
) -> dict:
    """The gate's decision on facts read now, as evidence, or refuse."""
    limit = HARNESS_MAX_UNITS
    if type(limit) is not int or len(units) > limit:
        raise AdmissionError(
            f"automatic promotion refused: {len(units)} units; the limit is {limit}"
        )
    context = context if type(context) is HarnessContext else HarnessContext()
    answer = _ask_harness_gate(
        gate,
        "decide",
        fetch,
        repository=selector.repository,
        pull_request=selector.pr,
        head=selector.head,
        units=tuple((unit.citation, unit.rulespec_path) for unit in units),
        encoder_head_versioned=context.encoder_head_versioned,
        signing_encoder_version=context.signing_encoder_version,
        prior_dispatches=context.prior_dispatches,
        corpus_pin_pull_requests=context.corpus_pin_pull_requests,
        signed_pull_requests=context.signed_pull_requests,
    )
    if type(answer) is not tuple or len(answer) != 2:
        raise AdmissionError("automatic promotion refused: no decision")
    status, reasons = answer
    if type(status) is not str or not status or reasons != ():
        told = reasons if type(reasons) is tuple and reasons else ("no decision",)
        raise AdmissionError(
            "automatic promotion refused: " + "; ".join(str(r) for r in told)
        )
    return {"review_status": status}


def _require_harness_gate(gate: object) -> None:
    """Refuse a gate module that is absent or not beside this file.

    This module imports nothing of the package (the root provisioner loads it
    alone; the merge guard bundle holds no gate). The caller passes the gate,
    ``auto_promotion_admission``. It must come from this file's directory: a
    gate of another version would bring its own switch, publishers and rules.
    It must be the imported module itself, not an object that names its file.
    A version guard, not a security boundary.
    """
    if gate is None:
        raise AdmissionError("the automatic promotion gate was not supplied")
    own = pathlib.Path(__file__).resolve().with_name("auto_promotion_admission.py")
    path = getattr(gate, "__file__", None)
    if (
        type(gate) is not types.ModuleType
        or sys.modules.get(getattr(gate, "__name__", None)) is not gate
        or type(path) is not str
        or pathlib.Path(path).resolve() != own
    ):
        raise AdmissionError(
            "the automatic promotion gate is not the one of this encoder"
        )


def _ask_harness_gate(gate: object, question: str, *args: object, **kwargs: object):
    """Call the gate; anything but an answer is a refusal."""
    _require_harness_gate(gate)
    try:
        return getattr(gate, question)(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - no answer, no admission
        raise AdmissionError(f"automatic promotion refused: {exc}") from exc


def _harness_status_unchanged(
    selector: PromotionSelector | BatchPromotionSelector,
    evidence: dict,
    fetch: Callable[[str], object],
    gate: object,
) -> bool:
    """Read the status list again: still one trusted ``success``, the same one."""
    return (
        _ask_harness_gate(
            gate,
            "status_unchanged",
            fetch,
            repository=selector.repository,
            head=selector.head,
            review_status=evidence.get("review_status"),
        )
        is True
    )


def _enrolled_run_account(run: dict, field: str, label: str) -> tuple[int, str]:
    account = _object(run.get(field), label)
    identity = account.get("id")
    if (
        type(identity) is not int
        or identity not in TRUSTED_SIGNING_REVIEWERS
        or account.get("login") != TRUSTED_SIGNING_REVIEWERS[identity]
        or account.get("type") != "User"
    ):
        raise AdmissionError("dispatch actor is not a verified enrolled signing owner")
    return identity, account["login"]


def _enrolled_dispatcher(run: dict, selector: PromotionSelector) -> dict:
    """The live run's dispatcher as one enrolled owner account, or refuse.

    Two accounts are read from the live run and must be the same enrolled
    identity: ``actor``, who dispatched the run and chose its inputs, and
    ``triggering_actor``, who started this attempt. So an owner's re-run of
    another account's dispatch refuses, and so does another account's re-run
    of an owner's dispatch. For each, the numeric id is the identity, the
    login must be the enrolled login of that id, and the account type must be
    ``User``. The selector's actor must be that login. A missing or malformed
    field refuses.

    Type ``User`` excludes Apps and bots. It does not prove that a person
    acted: any session that holds the owner's token is that ``User``.
    """
    actor_id, _login = _enrolled_run_account(run, "actor", "run actor")
    triggering_id, login = _enrolled_run_account(
        run, "triggering_actor", "triggering actor"
    )
    if actor_id != triggering_id or selector.actor != login:
        raise AdmissionError("dispatch actor is not a verified enrolled signing owner")
    return {"login": login, "actor_id": actor_id, "triggering_actor_id": triggering_id}


def revalidate_admission(
    expected: object,
    *,
    fetch: Callable[[str], object] = github_json,
    harness_gate: object = None,
) -> dict:
    """Recheck the mutable authorization of a provisioned admission.

    The reads of one revalidation describe one moment
    (``_read_at_one_moment``). When the short retries of a pass slept longer
    than ``_REVALIDATION_RESTART_WAIT_SECONDS`` in total, the whole
    revalidation is run once more; when that later pass slept that long too,
    it is refused. A revalidation never waits for the reset of the hourly
    rate limit: it runs in or after the signing steps, and a used-up budget
    fails it at once. ``fetch`` must read GitHub on every call: a fetch that
    keeps answers would bring an old answer into a later pass.
    """
    return _read_at_one_moment(
        lambda: _revalidate_admission_once(expected, fetch, harness_gate),
        "revalidation",
        rerun_after_retries=True,
    )


def _read_at_one_moment(
    read_all: Callable[[], _Decision],
    label: str,
    *,
    rerun_after_retries: bool = False,
    restart_wait_seconds: float = _REVALIDATION_RESTART_WAIT_SECONDS,
    may_wait_for_reset: bool = False,
    reserve_reads: int = 0,
) -> _Decision:
    """Run all reads of one decision; never keep a read from before a wait.

    ``read_all`` takes every read of the decision, from the first one, and
    decides.

    - With ``may_wait_for_reset`` (the preflight of a signing job only), a
      read that waited for the stated reset of the primary limit ends its
      pass at once (``_ReadsRestart``); nothing of that pass is kept and the
      next pass reads everything again. Without it the reset is never waited
      for: a used-up budget fails the read at once.
    - With ``rerun_after_retries``, a pass whose short retries slept longer
      than ``restart_wait_seconds`` in total is discarded and run once more.
      When that later pass slept that long too, no pass describes one moment
      and the decision is refused. An admission passes ``0.0``: any sleep
      between its reads discards the pass.
    - With ``may_wait_for_reset`` and ``reserve_reads``, a pass that decided
      but whose last read left fewer requests than the reserve (including
      extra tree reads) is discarded too: the stated reset is waited for (the one wait
      of the process, within the same bounds) and the next pass reads
      everything again. A budget that is not stated, a reset beyond the
      bound, or a wait that was already used leaves the pass as it is.

    A refusal or a failed read of any pass is raised as it is. The passes are
    bounded: one process waits for the reset once, so at most
    ``_ONE_MOMENT_MAX_PASSES`` run. One decision is open at a time in the
    process: a second one, on any thread and in any loaded copy, is refused.
    """
    global _decision_open, _may_wait_for_reset
    with _reset_waits.lock:
        if _reset_waits.thread is not None:
            raise AdmissionError(f"{label} reads are nested in another decision")
        _reset_waits.thread = threading.get_ident()
    _decision_open = True
    _may_wait_for_reset = may_wait_for_reset is True
    try:
        rerun_used = False
        for _ in range(_ONE_MOMENT_MAX_PASSES):
            waited_before = _reset_waits.waited
            _read_budget.extra_tree_reads = 0
            _read_budget.last = None
            try:
                result = read_all()
            except _ReadsRestart:
                print(
                    f"GitHub admission {label}: a read waited for the rate-limit "
                    "reset; reading all of it again",
                    file=sys.stderr,
                )
                continue
            waited = _reset_waits.waited - waited_before
            if rerun_after_retries and waited > restart_wait_seconds:
                if rerun_used:
                    break
                rerun_used = True
                print(
                    f"GitHub admission {label}: reads waited {waited:.0f}s; "
                    "reading all of it again",
                    file=sys.stderr,
                )
                continue
            reserve = reserve_reads
            if type(reserve) is int and reserve > 0:
                reserve += _read_budget.extra_tree_reads
            reserve_wait = (
                _reserve_wait_seconds(reserve) if _may_wait_for_reset else None
            )
            if reserve_wait is None:
                return result
            print(
                f"GitHub admission {label}: fewer than {reserve} requests "
                f"are left for the rest of the job; waiting {reserve_wait:.0f}s "
                "for the stated reset, then reading all of it again",
                file=sys.stderr,
            )
            # Counted before the sleep: an interrupted wait is used up.
            with _reset_waits.lock:
                _reset_waits.started += 1
            time.sleep(reserve_wait)
        raise AdmissionError(f"{label} reads could not be taken at one moment")
    finally:
        _may_wait_for_reset = False
        _decision_open = False
        with _reset_waits.lock:
            _reset_waits.thread = None


def _reserve_wait_seconds(reserve_reads: int) -> float | None:
    """Seconds to wait so the rest of the job has its reads, or None.

    Decided from the budget headers of the last read of the pass, by the
    local clock. None when no wait is taken: nothing to reserve, the one
    wait of the process is used, the budget is not stated as plain digits,
    enough requests are left, the answer's ``Date`` does not fit the local
    clock, the stated reset already passed, or the wait is beyond
    ``_RESET_WAIT_MAX_SECONDS``.

    The count describes the budget of one runner address at one moment, and
    other users of that address spend it too. The reserve is advice for when
    to wait, not a promise that the later reads succeed.
    """
    if (
        not isinstance(reserve_reads, int)
        or isinstance(reserve_reads, bool)
        or reserve_reads <= 0
        or _reset_waits.started
    ):
        return None
    last = getattr(_read_budget, "last", None)
    if last is None:
        return None
    remaining, reset, answered = last
    if remaining is None or reset is None or remaining >= reserve_reads:
        return None
    if answered is not None and not _clock_fits(answered):
        # The same rule as for a refused read: no wait is computed from an
        # answer whose clock disagrees with the runner clock.
        return None
    distance = reset - time.time()
    if distance <= 0:
        # The window already ended: the next read states a new budget.
        return None
    wait = distance + _RESET_WAIT_MARGIN_SECONDS + _jitter_seconds()
    return wait if wait <= _RESET_WAIT_MAX_SECONDS else None


def reads_after_preflight(units: int, *, review_records: bool) -> int:
    """Reads one signing job still takes after its preflight admission.

    The root provisioner's admission (``11 + 2k``) and three revalidations
    of four reads: ``23 + 2k``. A run that reads its review records
    (``review_records`` exactly ``True``) takes one read more: ``24 + 2k``.
    """
    if not isinstance(units, int) or isinstance(units, bool) or units < 1:
        raise AdmissionError("unit count must be a positive integer")
    if not isinstance(review_records, bool):
        raise AdmissionError("review-record mode must be true or false")
    return (1 if review_records else 0) + (11 + 2 * units) + 3 * 4


def github_json_single_read(path: str, *, token: str | None = None) -> object:
    """One read that is a whole decision.

    Only for a caller whose decision is exactly this one read. A caller that
    combines several reads must not use it: each call is its own moment. It
    does not wait for the stated reset of the rate limit: in a signing job
    only the preflight does. ``token`` is for the review-record reader only
    (see the module docstring); without it the read is anonymous.
    """
    if token is None or token == "":
        # Exactly the read of a caller without a token.
        return _read_at_one_moment(lambda: github_json(path), "single read")
    _read_token_header(token)
    return _read_at_one_moment(lambda: github_json(path, token=token), "single read")


def _revalidate_admission_once(
    expected: object,
    fetch: Callable[[str], object],
    harness_gate: object = None,
) -> dict:
    payload = _object(expected, "provisioned admission")
    basis = payload.get("admission_basis")
    evidence_field = _basis_evidence_field(basis)
    if evidence_field is None:
        raise AdmissionError("unknown admission basis")
    # The batch form exists only while its switch is on.
    batch = MULTI_UNIT_PROMOTION_ENABLED is True and "records" in payload
    if set(payload) != {
        "schema",
        "selector",
        "records" if batch else "record",
        "workflow_commit",
        "admission_basis",
        evidence_field,
    } or payload.get("schema") != (BATCH_SCHEMA if batch else SCHEMA):
        raise AdmissionError("invalid provisioned admission")
    if basis != _admission_basis() and basis != BASIS_HARNESS:
        raise AdmissionError("admission basis is not the policy in force")
    selector = selector_from_payload(payload["selector"])
    if isinstance(selector, BatchPromotionSelector) is not batch:
        raise AdmissionError("invalid provisioned admission")
    # The selector's actor chooses the basis; a record may not name another.
    if (basis == BASIS_HARNESS) is not _harness_selected(selector):
        raise AdmissionError("admission basis is not the policy in force")
    root = "/repos/" + selector.repository
    _forget_read_budget()
    run = _object(
        fetch(f"/repos/TheAxiomFoundation/axiom-encode/actions/runs/{selector.run_id}"),
        "protected run",
    )
    _log_read_budget("revalidation", "first")
    if (
        run.get("status") != "in_progress"
        or run.get("head_sha") != payload["workflow_commit"]
        or _object(run.get("triggering_actor"), "triggering actor").get("login")
        != selector.actor
    ):
        raise AdmissionError("protected run changed after provisioning")
    if (
        basis == BASIS_OWNER_DISPATCH
        and _enrolled_dispatcher(run, selector) != payload["dispatcher"]
    ):
        raise AdmissionError("dispatching owner changed after provisioning")
    if basis == BASIS_HARNESS:
        _require_harness_gate(harness_gate)
        harness = _object(payload[HARNESS_EVIDENCE_FIELD], "harness evidence")
        # Compared as JSON text: ``1``, ``1.0`` and ``True`` are equal values.
        if (
            set(harness) != {"actor_id", "run_attempt", "review_status"}
            or type(harness["review_status"]) is not str
            or json.dumps(
                {k: v for k, v in harness.items() if k != "review_status"},
                sort_keys=True,
            )
            != json.dumps(_harness_run(run), sort_keys=True)
        ):
            raise AdmissionError("harness run changed after provisioning")
    pr_path = f"{root}/pulls/{selector.pr}"
    pr = _object(fetch(pr_path), "PR")
    base, author_id = _pr_identity(pr, selector)
    main = _object(fetch(root + "/git/ref/heads/main"), "main ref")
    _forget_read_budget()
    reviews = _pages(fetch, pr_path + "/reviews")
    _log_read_budget("revalidation", "last")
    if basis == BASIS_HARNESS:
        # The veto and the trusted review status are read live.
        _decisive_reviews(reviews)
        evidence_unchanged = _harness_status_unchanged(
            selector, harness, fetch, harness_gate
        )
    elif basis == BASIS_OWNER_DISPATCH:
        # No approval to compare; the veto is still read live.
        _decisive_reviews(reviews)
        evidence_unchanged = True
    else:
        evidence_unchanged = (
            _approved_reviews(reviews, selector, author_id) == payload["approvals"]
        )
    if (
        base
        != (
            _batch_records_base(payload["records"], selector)
            if batch
            else payload["record"]["base_sha"]
        )
        or _object(main.get("object"), "main object").get("sha") != base
        or not evidence_unchanged
    ):
        raise AdmissionError(
            "live approval or candidate differs from provisioned admission"
        )
    # The head and base are immutable Git objects already fully inspected by
    # the root provisioner. The signer separately rehashes the local primary
    # and companion; re-fetch only mutable authorization, not all source bytes.
    return payload


def _batch_records_base(records: object, selector: BatchPromotionSelector) -> str:
    """The one main base of a batch admission's records, or refuse.

    One record per unit, in the selector's order, each bound to its unit, all
    on one base.
    """
    if not isinstance(records, list) or len(records) != len(selector.units):
        raise AdmissionError("batch admission lacks one record per unit")
    bases = []
    for record, (citation, rulespec_path) in zip(records, selector.units):
        binding = _object(_object(record, "batch record").get("binding"), "binding")
        if (
            binding.get("citation") != citation
            or binding.get("rulespec_path") != rulespec_path
        ):
            raise AdmissionError(
                f"batch record is not bound to its unit {citation} ({rulespec_path})"
            )
        bases.append(record.get("base_sha"))
    # Compared, not hashed: a base of any JSON type refuses as an admission.
    if not isinstance(bases[0], str) or any(base != bases[0] for base in bases):
        raise AdmissionError("batch records differ in their main base")
    return bases[0]


def _batch_scope_issue(
    units: tuple[PromotionSelector, ...], files: list[dict]
) -> str | None:
    """Name the unit or the file that makes a batch's change set wrong.

    The change set of the candidate must be exactly the named units: each
    unit's primary and companion, both added, and at most the derived index
    besides. A unit the operator did not name shows as a file of no named
    unit; a named unit the candidate lacks shows as a missing file.
    """
    status = {}
    for item in files:
        path = item.get("filename")
        if not isinstance(path, str) or path in status:
            return "candidate PR lists an invalid or duplicate changed file"
        status[path] = item.get("status")
    owned = {}
    for unit in units:
        for path in (unit.rulespec_path, unit.companion):
            owned[path] = unit
            label = f"unit {unit.citation} ({unit.rulespec_path})"
            if path not in status:
                return f"candidate PR lacks {path} of {label}"
            if status[path] != "added":
                return f"candidate PR does not add {path} of {label}"
    for path in sorted(status):
        if path not in owned and path != INDEX_PATH:
            return (
                f"candidate PR changes {path}, which belongs to no unit named "
                "in the dispatch"
            )
    return None


def _pages(fetch: Callable[[str], object], path: str) -> list[dict]:
    result = []
    for page in range(1, MAX_PAGES + 1):
        items = fetch(f"{path}?per_page=100&page={page}")
        if not isinstance(items, list) or len(items) > 100:
            raise AdmissionError("invalid paginated GitHub response")
        result.extend(_object(item, "list entry") for item in items)
        if len(items) < 100:
            return result
    raise AdmissionError("GitHub admission pagination limit reached")


def _pr_identity(pr: dict, selector: PromotionSelector) -> tuple[str, int]:
    head = _object(pr.get("head"), "PR head")
    base = _object(pr.get("base"), "PR base")
    author = _object(pr.get("user"), "PR author")
    if (
        pr.get("number") != selector.pr
        or pr.get("state") != "open"
        or pr.get("merged") is not False
        or head.get("sha") != selector.head
        or head.get("ref") != selector.branch
        or _object(head.get("repo"), "head repository").get("full_name")
        != selector.repository
        or _object(base.get("repo"), "base repository").get("full_name")
        != selector.repository
        or base.get("ref") != "main"
        or not re.fullmatch(r"[0-9a-f]{40}", str(base.get("sha", "")))
        or type(author.get("id")) is not int
    ):
        raise AdmissionError("candidate PR identity, head, or main base differs")
    return base["sha"], author["id"]


def _decisive_reviews(reviews: list[dict]) -> dict[int, dict]:
    """Each reviewer's latest decisive review; refuse on the veto.

    Any reviewer's outstanding changes-requested review refuses, under both
    admission bases. It is not limited to enrolled owners.
    """
    # Order and reviewer identity decide the veto, so neither may be guessed.
    for review in reviews:
        if any(
            type(value) is not int or value <= 0
            for value in (
                review.get("id"),
                _object(review.get("user"), "reviewer").get("id"),
            )
        ):
            raise AdmissionError("review or reviewer identity is malformed")
    decisive: dict[int, dict] = {}
    for review in sorted(reviews, key=lambda item: item["id"]):
        reviewer = review["user"]
        identity = reviewer["id"]
        state = review.get("state")
        if state in {"CHANGES_REQUESTED", "APPROVED", "DISMISSED"}:
            decisive[identity] = review
        elif state not in {"COMMENTED", "PENDING"}:
            raise AdmissionError("unknown review state")
    if any(review["state"] == "CHANGES_REQUESTED" for review in decisive.values()):
        raise AdmissionError("candidate has unresolved changes requested")
    return decisive


def _approved_reviews(
    reviews: list[dict], selector: PromotionSelector, author_id: int
) -> list[dict]:
    decisive = _decisive_reviews(reviews)
    approvals = []
    for identity, review in decisive.items():
        reviewer = review["user"]
        if (
            identity in TRUSTED_SIGNING_REVIEWERS
            and reviewer.get("login") == TRUSTED_SIGNING_REVIEWERS[identity]
            and reviewer.get("type") == "User"
            and identity != author_id
            and reviewer["login"].lower() != selector.actor.lower()
            and review.get("state") == "APPROVED"
            and review.get("commit_id") == selector.head
            and type(review.get("id")) is int
            and review["id"] > 0
        ):
            approvals.append({"reviewer_id": identity, "review_id": review["id"]})
    if not approvals:
        raise AdmissionError(
            "candidate lacks an independent exact-head signing-owner approval"
        )
    return sorted(approvals, key=lambda value: value["reviewer_id"])


def verify_reviewed_pr(
    selector: PromotionSelector | BatchPromotionSelector,
    *,
    fetch: Callable[[str], object] = github_json,
    harness_context: HarnessContext | None = None,
    harness_gate: object = None,
    may_wait_for_reset: bool = False,
    reserve_reads: int = 0,
    read_token: str | None = None,
) -> dict:
    """Derive a module-bound admission from live GitHub state.

    No admission holds a read from before a wait (``_read_at_one_moment``):
    a pass in which any read slept, for a short retry or for the reset of
    the hourly rate limit, is discarded and all reads are taken again from
    the first one; when the later pass slept too, the admission is refused.
    So the main ref, the pull request and the reviews of an admission are
    read without a sleep between them. ``fetch`` must read GitHub on every
    call: a fetch that keeps answers would bring an old answer into the
    later pass.

    ``may_wait_for_reset`` is for the preflight of a signing job only: with
    it a used-up hourly budget is waited for once, and ``reserve_reads``
    (``reads_after_preflight``) makes the preflight wait for the reset
    before the rest of the job would run out of requests. Every other
    caller leaves both off: a used-up budget fails its admission at once.

    ``OWNER_APPROVAL_REQUIRED`` decides the basis: an enrolled owner's dispatch
    of the run (``False``) or an independent enrolled owner's approval of the
    exact head (``True``). The admission names its basis.

    New modules only. The exact primary/companion and optional derived index
    are the only allowed changes. No fork, stacked base, deleted/renamed file,
    signed-manifest change, workflow change or unrelated candidate is admitted.

    A ``BatchPromotionSelector`` (``MULTI_UNIT_PROMOTION_ENABLED``) names every
    unit of the candidate. The same reads and rules apply; the change set must
    be exactly the primaries and companions of the named units, and the
    admission carries one record per unit, each equal to the record of a
    single-unit admission of that unit.

    ``read_token`` (the preflight only; see the module docstring) makes every
    read of the admission send the job's read-only token, with the default
    ``fetch`` only. Its answers state the token's budget, not the anonymous
    budget that the rest of the job reads from. So when ``reserve_reads`` is
    set, a passed admission takes one more read, anonymous, of the run object:
    its answer decides nothing, and only its budget headers decide whether
    the preflight waits for the reset (``_reserve_wait_seconds``). When that
    read meets a used-up budget, the preflight waits for the reset as for any
    other read, and the whole admission is read again. A short retry of that
    read discards the pass as for any read of an admission (and a second one
    refuses it): it fails closed, never open. Without a token nothing
    changes.
    """
    reread_stale_run = may_wait_for_reset is True
    if read_token is None or read_token == "":

        def read_all() -> dict:
            return _verify_reviewed_pr_once(
                selector,
                fetch,
                harness_context=harness_context,
                harness_gate=harness_gate,
                reread_stale_run=reread_stale_run,
            )

    else:
        _read_token_header(read_token)
        if fetch is not github_json:
            raise AdmissionError("a read token needs the default GitHub reader")

        def read_all() -> dict:
            admission = _verify_reviewed_pr_once(
                selector,
                lambda path: github_json(path, token=read_token),
                harness_context=harness_context,
                harness_gate=harness_gate,
                reread_stale_run=reread_stale_run,
            )
            if (
                may_wait_for_reset is True
                and type(reserve_reads) is int
                and reserve_reads > 0
            ):
                _forget_read_budget()
                github_json(
                    "/repos/TheAxiomFoundation/axiom-encode/actions/runs/"
                    + selector.run_id
                )
                _log_read_budget("admission", "anonymous budget")
            return admission

    return _read_at_one_moment(
        read_all,
        "decision",
        rerun_after_retries=True,
        restart_wait_seconds=0.0,
        may_wait_for_reset=may_wait_for_reset,
        reserve_reads=reserve_reads,
    )


def _observed_text(value: object) -> str:
    """A log-safe, short text of one public run field, or ``missing``."""
    if value is None:
        return "missing"
    text = re.sub(r"[^ -~]", "?", repr(value))
    if len(text) > _RUN_OBSERVED_TEXT_CHARS:
        text = text[: _RUN_OBSERVED_TEXT_CHARS - 3] + "..."
    return text


def _run_binding_issues(
    run: dict, selector: PromotionSelector | BatchPromotionSelector
) -> list[tuple[str, bool]]:
    """Each failed condition of the run binding, and whether a stale read explains it.

    A condition is explained by a stale read only when its field is absent or
    null, or when the status is one from before ``in_progress``. Every other
    failure is a present value that differs, and refuses at once.
    """
    failures: list[tuple[str, bool]] = []

    def check(name: str, expected: str, observed: object, matches: bool) -> None:
        if observed is None:
            failures.append((f"{name} expected {expected}, observed missing", True))
        elif not matches:
            failures.append(
                (
                    f"{name} expected {expected}, observed {_observed_text(observed)}",
                    False,
                )
            )

    run_id = run.get("id")
    check("id", repr(selector.run_id), run_id, str(run_id) == selector.run_id)
    for name, expected in (
        ("event", "workflow_dispatch"),
        ("path", _RUN_EXPECTED_PATH),
        ("head_branch", "main"),
    ):
        observed = run.get(name)
        check(name, repr(expected), observed, observed == expected)
    status = run.get("status")
    if isinstance(status, str) and status in _RUN_STATUSES_BEFORE_IN_PROGRESS:
        failures.append(
            (f"status expected 'in_progress', observed {_observed_text(status)}", True)
        )
    else:
        check("status", "'in_progress'", status, status == "in_progress")
    head_sha = run.get("head_sha")
    check(
        "head_sha",
        "40 lowercase hex characters",
        head_sha,
        isinstance(head_sha, str)
        and re.fullmatch(r"[0-9a-f]{40}", head_sha) is not None,
    )
    actor = run.get("triggering_actor")
    if actor is None or isinstance(actor, dict):
        login = actor.get("login") if isinstance(actor, dict) else None
        check(
            "triggering_actor.login",
            repr(selector.actor),
            login,
            login == selector.actor,
        )
    else:
        failures.append(
            (
                "triggering_actor expected an object, observed "
                + _observed_text(actor),
                False,
            )
        )
    return failures


def _run_reread_wait_seconds() -> float | None:
    """Seconds before the next read of a run object that is not yet complete.

    None when this process has used its ``_RUN_REREAD_MAX_READS`` re-reads, or
    when the wait does not fit the process's short-sleep bound.
    """
    used = _reset_waits.run_rereads
    if type(used) is not int or not 0 <= used < _RUN_REREAD_MAX_READS:
        return None
    wait = _RETRY_BASE_BACKOFF_SECONDS * 2**used + _jitter_seconds()
    if _short_sleep_seconds() + wait > _RETRY_MAX_PROCESS_WAIT_SECONDS:
        return None
    return wait


def _live_signing_run(
    selector: PromotionSelector | BatchPromotionSelector,
    fetch: Callable[[str], object],
    *,
    reread_stale_run: bool,
) -> dict:
    """The live signing run, bound to the selector, or refuse naming each field.

    With ``reread_stale_run`` (the preflight only) a run object whose every
    failed condition a stale read explains is read again, within the bound of
    the process; only the newest answer is kept.
    """
    reads = 0
    while True:
        _forget_read_budget()
        run = _object(
            fetch(
                f"/repos/TheAxiomFoundation/axiom-encode/actions/runs/{selector.run_id}"
            ),
            "protected run",
        )
        reads += 1
        _log_read_budget("admission", "first")
        failures = _run_binding_issues(run, selector)
        if not failures:
            return run
        details = "; ".join(text for text, _stale in failures)
        wait = (
            _run_reread_wait_seconds()
            if reread_stale_run is True and all(stale for _text, stale in failures)
            else None
        )
        if wait is None:
            raise AdmissionError(
                "admission is not bound to the live central main signing run: "
                f"{details} (run object read {reads} time{'s' if reads != 1 else ''}"
                + (
                    f" in this pass; re-reads used in this process: "
                    f"{_reset_waits.run_rereads} of {_RUN_REREAD_MAX_READS})"
                    if reread_stale_run is True
                    else ")"
                )
            )
        print(
            "GitHub admission: the run object is not complete or not yet in "
            f"progress ({details}); reading it again in {wait:.0f}s",
            file=sys.stderr,
        )
        # Counted before the sleep: an interrupted wait is used up.
        with _reset_waits.lock:
            _reset_waits.run_rereads += 1
        time.sleep(wait)


def _verify_reviewed_pr_once(
    selector: PromotionSelector | BatchPromotionSelector,
    fetch: Callable[[str], object],
    *,
    harness_context: HarnessContext | None = None,
    harness_gate: object = None,
    reread_stale_run: bool = False,
) -> dict:
    batch = isinstance(selector, BatchPromotionSelector)
    if batch:
        _require_batch_in_force(selector)
    units = selector.unit_selectors() if batch else (selector,)
    # The first read of the pass: nothing read before a re-read is kept.
    run = _live_signing_run(selector, fetch, reread_stale_run=reread_stale_run)
    basis = BASIS_HARNESS if _harness_selected(selector) else _admission_basis()
    dispatcher = (
        _enrolled_dispatcher(run, selector) if basis == BASIS_OWNER_DISPATCH else None
    )
    harness_run = _harness_run(run) if basis == BASIS_HARNESS else None
    if basis == BASIS_HARNESS:
        _require_harness_gate(harness_gate)
    root = "/repos/" + selector.repository
    pr_path = f"{root}/pulls/{selector.pr}"
    before = _object(fetch(pr_path), "PR")
    base, author_id = _pr_identity(before, selector)
    main = _object(fetch(root + "/git/ref/heads/main"), "main ref")
    if _object(main.get("object"), "main object").get("sha") != base:
        raise AdmissionError("PR base is not the current main head")
    comparison = _object(
        fetch(f"{root}/compare/{base}...{selector.head}"), "candidate ancestry"
    )
    if (
        comparison.get("status") != "ahead"
        or _object(comparison.get("merge_base_commit"), "merge base").get("sha") != base
    ):
        raise AdmissionError("candidate must descend from the current main head")
    branch = urllib.parse.quote(selector.branch, safe="")
    tip = _object(fetch(root + "/git/ref/heads/" + branch), "candidate ref")
    if _object(tip.get("object"), "candidate object").get("sha") != selector.head:
        raise AdmissionError("candidate branch moved")
    files = _pages(fetch, pr_path + "/files")
    expected = {path for unit in units for path in (unit.rulespec_path, unit.companion)}
    tree = None
    base_tree = _whole_tree(fetch, root, base, "base")
    if base_tree is None:
        base_tree, tree = _walk_comparison(fetch, root, comparison, selector.head, 1)
    if batch:
        on_main = {
            entry.get("path") for entry in base_tree["tree"] if isinstance(entry, dict)
        }
        for unit in units:
            for path in (unit.rulespec_path, unit.companion):
                if path in on_main:
                    raise AdmissionError(
                        f"{path} of unit {unit.citation} ({unit.rulespec_path}) "
                        "already exists on main"
                    )
    if any(
        entry.get("path") in expected
        for entry in base_tree["tree"]
        if isinstance(entry, dict)
    ):
        raise AdmissionError("new candidate paths already exist on main")
    paths = [item.get("filename") for item in files]
    if batch:
        # The same rules as below, with the unit or the file named.
        issue = _batch_scope_issue(units, files)
        if issue is not None:
            raise AdmissionError(issue)
    if (
        len(set(paths)) != len(paths)
        or not expected.issubset(paths)
        or not set(paths).issubset(expected | {INDEX_PATH})
        or before.get("changed_files") != len(files)
        or any(
            item.get("status") != "added"
            for item in files
            if item.get("filename") in expected
        )
        or any(item.get("status") not in {"added", "modified"} for item in files)
    ):
        raise AdmissionError("candidate PR changes files outside its new module scope")

    reviews = _pages(fetch, pr_path + "/reviews")
    if basis == BASIS_HARNESS:
        # No account approves; the veto still refuses. The gate decides
        # below, after the candidate bytes were read.
        _decisive_reviews(reviews)
        evidence: object = harness_run
        purpose = (
            "Automatic promotion: a first-attempt run of the Actions bot, "
            "admitted by auto_promotion_gate on live facts and one trusted "
            "review status; no account approval; new-module promotion only."
        )
    elif basis == BASIS_OWNER_DISPATCH:
        # No approval is required; an outstanding changes-requested review
        # still refuses.
        _decisive_reviews(reviews)
        evidence = dispatcher
        purpose = (
            "Enrolled signing-owner dispatch of the protected signing run; no "
            "owner approval of the RuleSpec PR; new-module promotion only."
        )
    else:
        evidence = _approved_reviews(reviews, selector, author_id)
        purpose = "Live exact-head independent signing-owner approval on the RuleSpec PR; new-module promotion only."

    digests = {}
    contents = {}
    if tree is None:
        tree = _whole_tree(fetch, root, selector.head, "candidate")
        if tree is None:
            base_tree, tree = _walk_comparison(
                fetch, root, comparison, selector.head, 2
            )
    entries = _require_immutable_delta(base_tree, tree, files, comparison)
    for path in sorted(expected):
        entry = entries.get(path, {})
        if entry.get("type") != "blob" or entry.get("mode") != "100644":
            raise AdmissionError("candidate file is not a non-executable regular blob")
        listed = entry.get("size")
        by_blob_id = type(listed) is int and listed > CONTENTS_API_MAX_BYTES
        if by_blob_id and listed > MAX_CANDIDATE_FILE_BYTES:
            raise AdmissionError("candidate file exceeds its size bound")
        blob = _object(
            fetch(
                f"{root}/git/blobs/{entry['sha']}"
                if by_blob_id
                else f"{root}/contents/{urllib.parse.quote(path, safe='/')}?ref={selector.head}"
            ),
            "candidate file",
        )
        if (
            # A blob answer names no path and no type: both come from the tree.
            (
                not by_blob_id
                and (blob.get("type") != "file" or blob.get("path") != path)
            )
            or blob.get("encoding") != "base64"
            or blob.get("sha") != entry.get("sha")
        ):
            raise AdmissionError("candidate content is not a regular file")
        try:
            raw = base64.b64decode("".join(blob["content"].splitlines()), validate=True)
        except (KeyError, TypeError, ValueError) as exc:
            raise AdmissionError("candidate content encoding is invalid") from exc
        if (
            len(raw) != blob.get("size")
            or len(raw) > MAX_CANDIDATE_FILE_BYTES
            or (by_blob_id and len(raw) != listed)
        ):
            raise AdmissionError("candidate content size differs")
        if by_blob_id and _git_blob_id(raw) != entry["sha"]:
            raise AdmissionError("candidate content does not hash to its Git blob id")
        digests[path] = hashlib.sha256(raw).hexdigest()
        contents[path] = raw
    # Under both admission bases: a candidate without the source pin fails the
    # protected binding check after the signing approval (signing run
    # 45328443323). Refuse it here, before the admission exists.
    if batch:
        # Every unit of a batch carries its own pin, checked against its own
        # citation, in unit order; the refusal names the unit.
        for unit in units:
            try:
                require_candidate_source_pin(
                    contents[unit.rulespec_path], unit.citation
                )
            except AdmissionError as exc:
                error = AdmissionError(
                    f"unit {unit.citation} ({unit.rulespec_path}): {exc}"
                )
                error.detail = getattr(exc, "detail", str(exc))  # type: ignore[attr-defined]
                raise error from exc
    else:
        require_candidate_source_pin(
            contents[selector.rulespec_path], selector.citation
        )

    if basis == BASIS_HARNESS:
        evidence = {
            **harness_run,  # type: ignore[dict-item]
            **_harness_decision(selector, units, harness_context, fetch, harness_gate),
        }

    # Refuse changes during the API sequence rather than carrying an old
    # approval across a new head/base. Before signing and publication, recheck
    # mutable authorization; the signer rehashes local immutable source bytes.
    after = _object(fetch(pr_path), "PR recheck")
    if _pr_identity(after, selector) != (base, author_id):
        raise AdmissionError("candidate PR moved during admission")
    _forget_read_budget()
    reviews_again = _pages(fetch, pr_path + "/reviews")
    _log_read_budget("admission", "last")
    if reviews_again != reviews:
        raise AdmissionError("candidate reviews changed during admission")

    def record(unit: PromotionSelector) -> dict:
        return {
            "schema": "axiom-encode/reviewed-rulespec-admission/v1",
            "country": unit.country,
            "rulespec_ref": unit.head,
            "rulespec_pr": unit.pr,
            "pr_base_branch": unit.branch,
            "base_sha": base,
            "binding": {
                "citation": unit.citation,
                "rulespec_path": unit.rulespec_path,
                "rulespec_sha256": digests[unit.rulespec_path],
                "companion_sha256": digests[unit.companion],
            },
            "declared": None,
            "purpose": purpose,
        }

    if batch:
        return {
            "schema": BATCH_SCHEMA,
            "workflow_commit": run["head_sha"],
            "selector": selector.payload(),
            "admission_basis": basis,
            _basis_evidence_field(basis): evidence,
            "records": [record(unit) for unit in units],
        }
    return {
        "schema": SCHEMA,
        "workflow_commit": run["head_sha"],
        "selector": selector.__dict__,
        "admission_basis": basis,
        _basis_evidence_field(basis): evidence,
        "record": record(selector),
    }
