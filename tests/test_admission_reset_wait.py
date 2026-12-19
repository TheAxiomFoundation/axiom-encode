"""The stated reset of the primary rate limit is waited for once, in a decision.

A decision here is ``github_json_single_read``: one read that is run by
``_read_at_one_moment``, as the admission and the revalidation are. The clock
and the API are scripted (``World``); no test sleeps or opens a connection.
"""

from __future__ import annotations

import email.utils
import importlib.util
import re
import sys
import threading
import types
import urllib.error
from pathlib import Path

import pytest

from axiom_encode import reviewed_pr_admission as admission
from tests.test_admission_read_retry import (
    LIMIT_BODY,
    NOW,
    PATH,
    POLICY_BODY,
    SECONDARY_BODY,
    URL,
    Response,
    World,
    http_error,
    primary_limit,
)

HOUR = 3600


@pytest.fixture
def world(monkeypatch):
    """A scripted API and clock, with the wait counters of a new process."""

    def build(answers, *, jitter=0.0):
        monkeypatch.setattr(admission._reset_waits, "started", 0)
        monkeypatch.setattr(admission._reset_waits, "thread", None)
        monkeypatch.setattr(admission, "_decision_open", False)
        monkeypatch.setattr(admission, "_may_wait_for_reset", False)
        return World(monkeypatch, answers, jitter=jitter)

    return build


def waiting_read(path=PATH):
    """One read as a decision that may wait for the reset (the preflight)."""
    return admission._read_at_one_moment(
        lambda: admission.github_json(path), "single read", may_wait_for_reset=True
    )


def limit(headers, *, code=403, reason="rate limit exceeded", body=LIMIT_BODY):
    return http_error(code, reason, headers, body)


def test_the_constants_bound_one_process_to_eighty_minutes():
    assert admission._RESET_WAIT_MAX_SECONDS == 3900.0
    assert admission._RESET_WAIT_MARGIN_SECONDS == 10.0
    assert admission._ONE_MOMENT_MAX_PASSES == 3
    assert (
        admission._RESET_WAIT_MAX_SECONDS + admission._RETRY_MAX_PROCESS_WAIT_SECONDS
        == 80 * 60
    )
    # The anonymous window is one hour: a full window fits the cap.
    assert HOUR + admission._RESET_WAIT_MARGIN_SECONDS + 1 < 3900


def _workflow_text():
    root = Path(__file__).resolve().parents[1]
    return (root / ".github/workflows/targeted-signed-reencode.yml").read_text()


def test_one_signing_job_sleeps_at_most_140_of_its_240_minutes():
    """Only the preflight waits for the reset; every reading process may
    also sleep its short-retry budget."""
    assert admission.SIGNING_JOB_READING_PROCESSES == 5
    worst = (
        admission._RESET_WAIT_MAX_SECONDS
        + admission.SIGNING_JOB_READING_PROCESSES
        * admission._RETRY_MAX_PROCESS_WAIT_SECONDS
    )
    assert worst == 8400.0 == 140 * 60
    # The preflight's re-reads of a run object that is not yet complete sleep
    # inside the same 900 seconds of that process (``_short_sleep_seconds``).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(admission._reset_waits, "run_rereads", 3)
        assert admission._short_sleep_seconds() == admission._reset_waits.waited + 17.0
    workflow = _workflow_text()
    encode = workflow.split("\n  encode:\n", 1)[1]
    (limit_minutes,) = re.findall(r"(?m)^    timeout-minutes: (\d+)$", encode)
    assert int(limit_minutes) == 240 and worst <= 240 * 60 - 6000
    # No step of the job has a limit of its own that a wait could cross.
    assert not re.search(r"(?m)^ {6,}timeout-minutes:", encode)
    # After the preflight no process sleeps longer than its short retries.
    assert admission._RETRY_MAX_PROCESS_WAIT_SECONDS == 900.0


def test_the_job_has_exactly_the_five_reading_processes_of_the_bound():
    """Each process that reads the admission API in the signing job."""
    encode = _workflow_text().split("\n  encode:\n", 1)[1]
    readers = {
        "prepare_reviewed_pr_promotion.py prepare": 1,
        "read_promotion_review_records.py": 1,
        "provision_verification_supervisor.py": 1,
        "prepare_reviewed_pr_promotion.py verify-publication": 1,
    }
    for command, count in readers.items():
        assert encode.count(command) >= count, command
    # The fifth is the promotion command (two revalidations in one process).
    assert len(readers) + 1 == admission.SIGNING_JOB_READING_PROCESSES


def test_only_the_preflight_opens_a_decision_that_may_wait_for_the_reset():
    """The root provisioner, the review-record reader, the promotion command
    and the publication recheck never wait: no wait while the apply signer
    holds the signing key and none after a signed commit exists."""
    root = Path(__file__).resolve().parents[1]
    users = []
    for folder in ("scripts", "src"):
        for path in sorted((root / folder).rglob("*.py")):
            text = path.read_text()
            if "may_wait_for_reset=True" in text or "reserve_reads=" in text:
                users.append(path.relative_to(root).as_posix())
    assert users == [
        "scripts/prepare_reviewed_pr_promotion.py",
        "src/axiom_encode/reviewed_pr_admission.py",
        "src/axiom_encode/reviewed_replacement_run.py",
    ]
    # In each module itself: only the pass-through of ``verify_reviewed_pr``
    # and of the replacement run binding's ``verify_replacement_run``.
    for source in (
        Path(admission.__file__).read_text(),
        (root / "src/axiom_encode/reviewed_replacement_run.py").read_text(),
    ):
        assert "may_wait_for_reset=True" not in source
        assert source.count("may_wait_for_reset=may_wait_for_reset") == 1
        assert source.count("reserve_reads=reserve_reads") == 1
    script = (root / "scripts/prepare_reviewed_pr_promotion.py").read_text()
    prepare = script.split('if args.command == "verify-publication":')[1]
    recheck, prepare = prepare.split("helper = load(", 1)
    assert "may_wait_for_reset" not in recheck and "revalidate_admission" in recheck
    # The new-module preflight and the reviewed replacement preflight.
    assert prepare.count("may_wait_for_reset=True") == 2


def test_the_single_read_decision_does_not_wait_for_the_reset(world, capsys):
    """The review-record reader: one read, no wait for the hourly reset."""
    api = world([primary_limit(reset_in=59 * 60), Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError) as caught:
        admission.github_json_single_read(PATH)
    assert caught.value.code == 403
    assert api.sleeps == [] and admission._reset_waits.started == 0
    assert admission._reset_waits.thread is None


@pytest.mark.parametrize("value", [1, "true", "yes", None, 0, False])
def test_only_the_exact_true_switch_opens_a_waiting_decision(world, value):
    api = world([primary_limit(reset_in=59 * 60), Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError):
        admission._read_at_one_moment(
            lambda: admission.github_json(PATH), "test", may_wait_for_reset=value
        )
    assert api.sleeps == [] and admission._may_wait_for_reset is False


def test_the_waiting_switch_is_closed_after_every_decision(world):
    api = world(
        [
            Response(1),
            primary_limit(reset_in=59 * 60),
            Response({"never": "read"}),
        ]
    )
    assert waiting_read(PATH) == 1
    assert admission._may_wait_for_reset is False
    # A later decision without the switch does not inherit it.
    with pytest.raises(urllib.error.HTTPError):
        admission.github_json_single_read(PATH)
    assert api.sleeps == []


def test_a_refused_waiting_decision_closes_the_switch(world):
    world([])

    def refuses():
        assert admission._may_wait_for_reset is True
        raise admission.AdmissionError("no")

    with pytest.raises(admission.AdmissionError, match="^no$"):
        admission._read_at_one_moment(refuses, "test", may_wait_for_reset=True)
    assert admission._may_wait_for_reset is False
    assert admission._decision_open is False


# --- the shared state: one decision at a time, every field shared ------------


def test_a_decision_on_a_second_thread_is_refused_while_one_is_open(world):
    """One decision is open at a time in the process: a second thread that
    enters is refused, and the first decision is not disturbed."""
    api = world([Response({"n": 1})])
    caught = []

    def second_decision():
        try:
            admission._read_at_one_moment(
                lambda: admission.github_json(PATH), "second", may_wait_for_reset=True
            )
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            caught.append(exc)

    def decide():
        thread = threading.Thread(target=second_decision)
        thread.start()
        thread.join()
        # The refused entry changed nothing of the open decision.
        assert admission._reset_waits.thread == threading.get_ident()
        assert admission._decision_open is True
        assert admission._may_wait_for_reset is True
        return admission.github_json(PATH)

    assert admission._read_at_one_moment(decide, "first", may_wait_for_reset=True) == {
        "n": 1
    }
    (error,) = caught
    assert isinstance(error, admission.AdmissionError)
    assert "second reads are nested in another decision" in str(error)
    assert len(api.requests) == 1 and admission._reset_waits.thread is None


def test_the_entry_check_and_the_claim_are_one_step_under_the_lock(world):
    """The check of the open decision and its claim hold the shared lock:
    a thread that holds the lock keeps every decision out until it lets go."""
    world([Response(1)])
    lock = admission._reset_waits.lock
    entered, release = threading.Event(), threading.Event()
    done = []

    def decision():
        entered.set()
        done.append(admission.github_json_single_read(PATH))

    assert lock.acquire(timeout=5)
    try:
        thread = threading.Thread(target=decision)
        thread.start()
        assert entered.wait(5)
        thread.join(0.2)
        # Still waiting for the lock: nothing was claimed and nothing read.
        assert thread.is_alive() and admission._reset_waits.thread is None
        assert done == []
    finally:
        lock.release()
    thread.join(5)
    release.set()
    assert done == [1] and admission._reset_waits.thread is None


def _load_copy(monkeypatch, name):
    spec = importlib.util.spec_from_file_location(name, admission.__file__)
    copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, copy)
    spec.loader.exec_module(copy)
    return copy


def test_the_short_retry_budget_of_the_process_is_shared_by_every_copy(
    world, monkeypatch
):
    """Review finding: the 900 seconds were counted per loaded copy."""

    def slow():
        return http_error(429, "Too Many Requests", {"Retry-After": "290"})

    api = world([slow(), Response(1), slow(), Response(2), slow(), Response(3)])
    copy = _load_copy(monkeypatch, "_budget_copy")
    monkeypatch.setattr(copy, "_jitter_seconds", lambda: 0.0)
    assert copy._reset_waits is admission._reset_waits
    assert admission.github_json(PATH) == 1
    assert copy.github_json(PATH) == 2
    assert admission._reset_waits.waited == 580.0
    admission._reset_waits.waited = 700.0
    # 700 + 290 is beyond 900 for the copy as well as for the package module.
    with pytest.raises(urllib.error.HTTPError):
        copy.github_json(PATH)
    assert api.sleeps == [290.0, 290.0] and len(api.requests) == 5
    assert not hasattr(copy, "_process_waited")
    assert not hasattr(admission, "_process_waited")


def test_every_copy_shares_one_lock(monkeypatch):
    copy = _load_copy(monkeypatch, "_lock_copy")
    assert copy._reset_waits.lock is admission._reset_waits.lock
    assert sorted(vars(admission._reset_waits)) == [
        "lock",
        "run_rereads",
        "started",
        "thread",
        "waited",
    ]


@pytest.mark.parametrize(
    "older",
    [
        {},
        {"started": 1, "thread": None},
        {"started": 1},
        {"thread": None, "waited": 12.5},
        {"started": 1, "thread": None, "waited": 12.5, "later_field": "kept"},
    ],
    ids=["empty", "two fields", "started only", "no count", "a later field"],
)
def test_each_holder_field_has_its_own_default(monkeypatch, older):
    """Review finding: the first loaded copy fixed the shape of the holder,
    so a copy that knew more fields failed with ``AttributeError``. A copy
    adds the fields it knows and changes no value that is already there."""
    holder = types.SimpleNamespace(**older)
    monkeypatch.setitem(sys.__dict__, "_axiom_encode_admission_reset_waits", holder)
    copy = _load_copy(monkeypatch, "_older_holder_copy")
    assert copy._reset_waits is holder
    assert holder.started == older.get("started", 0)
    assert holder.thread is older.get("thread")
    assert holder.waited == older.get("waited", 0.0)
    assert holder.run_rereads == older.get("run_rereads", 0)
    assert hasattr(holder.lock, "acquire") and hasattr(holder.lock, "release")
    if "later_field" in older:
        assert holder.later_field == "kept"
    # The copy works on that holder: a wait that an older copy counted is
    # already used up for it.
    if older.get("started"):
        assert copy._reset_waits.started == 1


def test_a_copy_on_an_older_holder_reads_and_decides(monkeypatch):
    holder = types.SimpleNamespace(started=0, thread=None)
    monkeypatch.setitem(sys.__dict__, "_axiom_encode_admission_reset_waits", holder)
    copy = _load_copy(monkeypatch, "_older_holder_reader")
    answers = [Response({"n": 1})]

    class Opener:
        def open(self, request, timeout):
            return answers.pop(0)

    monkeypatch.setattr(copy.urllib.request, "build_opener", lambda *h: Opener())
    assert copy.github_json_single_read(PATH) == {"n": 1}
    assert holder.thread is None and holder.waited == 0.0


def test_a_reset_in_59_minutes_is_waited_for_and_the_read_starts_over(world, capsys):
    api = world([primary_limit(reset_in=59 * 60), Response({"n": 2})])
    assert waiting_read(PATH + "?per_page=100") == {"n": 2}
    assert api.sleeps == [59 * 60 + 10.0]
    assert len(api.requests) == 2
    assert admission._reset_waits.started == 1
    # The long wait does not use the budget of the short retries.
    assert admission._reset_waits.waited == 0.0
    assert admission._reset_waits.thread is None
    first, second = capsys.readouterr().err.splitlines()
    assert first == (
        f"GitHub admission read: HTTP 403 for {PATH}; attempt 1 of 4; "
        "waiting 3550s for the stated reset, then all reads of the decision "
        "start over; x-ratelimit-limit=60 x-ratelimit-remaining=0 "
        f"x-ratelimit-reset={int(NOW) + 3540} x-ratelimit-used=60 "
        "retry-after=- date=- x-github-request-id=AB12:CD34"
    )
    assert second == (
        "GitHub admission single read: a read waited for the rate-limit "
        "reset; reading all of it again"
    )
    assert "?" not in first and first.isascii() and first.isprintable()


def test_a_429_primary_limit_is_waited_for_too(world):
    error = limit(
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(NOW) + 1800)},
        code=429,
        reason="Too Many Requests",
        body=b"{}",
    )
    api = world([error, Response([1])])
    assert waiting_read(PATH) == [1]
    assert api.sleeps == [1810.0]


def test_a_reset_in_10_seconds_is_an_ordinary_retry(world, capsys):
    # 13 s fit the bounds of one read: the read is repeated in place, with
    # the margin of an ordinary retry.
    api = world([primary_limit(reset_in=10), Response({"n": 1})])
    assert waiting_read(PATH) == {"n": 1}
    assert api.sleeps == [13.0] and len(api.requests) == 2
    assert admission._reset_waits.started == 0
    assert admission._reset_waits.waited == 13.0
    (line,) = capsys.readouterr().err.splitlines()
    assert "retry in 13s" in line


def test_a_reset_in_two_hours_fails_without_waiting(world, capsys):
    api = world([primary_limit(reset_in=2 * HOUR), Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError) as caught:
        waiting_read(PATH)
    assert caught.value.code == 403 and caught.value.read() == LIMIT_BODY
    assert api.sleeps == [] and len(api.requests) == 1
    assert admission._reset_waits.started == 0
    assert admission._reset_waits.thread is None
    (line,) = capsys.readouterr().err.splitlines()
    assert (
        "attempt 1 of 4; a wait of 7210s for the reset is beyond the bound of "
        "3900s, not retried; " in line
    )


@pytest.mark.parametrize(
    ("reset_in", "jitter", "waits"),
    [
        (3890, 0.0, True),  # 3890 + 10 = 3900: the cap exactly
        (3889, 1.0, True),  # the jitter is part of the wait
        (3890, 0.5, False),  # 3900.5
        (3891, 0.0, False),
        (301, 0.0, True),  # 304 s: just beyond one read, so a reset wait
    ],
)
def test_the_cap_holds_for_the_whole_computed_wait(world, reset_in, jitter, waits):
    api = world([primary_limit(reset_in=reset_in), Response({"n": 1})], jitter=jitter)
    if waits:
        assert waiting_read(PATH) == {"n": 1}
        assert api.sleeps == [reset_in + 10.0 + jitter]
        assert api.sleeps[0] <= admission._RESET_WAIT_MAX_SECONDS
    else:
        with pytest.raises(urllib.error.HTTPError):
            waiting_read(PATH)
        assert api.sleeps == []


def test_the_last_wait_of_one_read_is_still_an_ordinary_retry(world):
    # 297 + 3 = 300 s fits one read: no reset wait is used.
    api = world([primary_limit(reset_in=297), Response(1)])
    assert waiting_read(PATH) == 1
    assert api.sleeps == [300.0] and admission._reset_waits.started == 0


FAR = str(int(NOW) + 59 * 60)
NOT_THE_PRIMARY_LIMIT = {
    "no remaining header": ({"X-RateLimit-Reset": FAR}, {}),
    "remaining not zero": (
        {"X-RateLimit-Remaining": "1", "X-RateLimit-Reset": FAR},
        {},
    ),
    "remaining malformed": (
        {"X-RateLimit-Remaining": "zero", "X-RateLimit-Reset": FAR},
        {},
    ),
    "no reset header": ({"X-RateLimit-Remaining": "0"}, {}),
    "reset not a number": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "soon"},
        {},
    ),
    "reset negative": ({"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "-5"}, {}),
    "reset float": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "1.8e9"},
        {},
    ),
    "reset 13 digits": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": "9" * 13},
        {},
    ),
    "reset an HTTP date": (
        {
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "Wed, 21 Oct 2037 07:28:00 GMT",
        },
        {},
    ),
    "numeric Retry-After beyond one read": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR, "Retry-After": "3000"},
        {},
    ),
    "malformed Retry-After": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR, "Retry-After": "soon"},
        {},
    ),
    "empty Retry-After": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR, "Retry-After": ""},
        {},
    ),
    "policy 403 with the headers of a used-up budget": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"reason": "Forbidden", "body": POLICY_BODY},
    ),
    "not found 403": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"reason": "Forbidden", "body": b'{"message":"Not Found"}'},
    ),
    "404 with the headers of a used-up budget": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"code": 404, "reason": "Not Found"},
    ),
    "401 with the words": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"code": 401},
    ),
    "secondary limit in the body, no Retry-After": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"reason": "Forbidden", "body": SECONDARY_BODY},
    ),
    "secondary limit in the reason of a 429": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"code": 429, "reason": "Secondary rate limit", "body": b"{}"},
    ),
    "503 with the headers and words of a used-up budget": (
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        {"code": 503},
    ),
    "429 without a remaining header": (
        {"X-RateLimit-Reset": FAR},
        {"code": 429, "reason": "Too Many Requests"},
    ),
    "429 with remaining not zero": (
        {"X-RateLimit-Remaining": "7", "X-RateLimit-Reset": FAR},
        {"code": 429, "reason": "Too Many Requests"},
    ),
    "429 without a reset header": (
        {"X-RateLimit-Remaining": "0"},
        {"code": 429, "reason": "Too Many Requests"},
    ),
}


@pytest.mark.parametrize("case", NOT_THE_PRIMARY_LIMIT, ids=list(NOT_THE_PRIMARY_LIMIT))
def test_an_answer_that_is_not_the_primary_limit_never_gets_the_long_wait(world, case):
    headers, kwargs = NOT_THE_PRIMARY_LIMIT[case]
    answers = [limit(headers, **kwargs)] + [limit(headers, **kwargs) for _ in range(3)]
    api = world([*answers, Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError):
        waiting_read(PATH)
    # Whatever short retries the answer gets, no wait reaches for the reset.
    assert sum(api.sleeps) <= admission._RETRY_MAX_TOTAL_WAIT_SECONDS
    assert all(seconds <= 20 for seconds in api.sleeps)
    assert admission._reset_waits.started == 0
    assert admission._reset_waits.thread is None


@pytest.mark.parametrize("local_offset", [-300, -120, 0, 120, 300])
def test_the_distance_to_the_reset_is_measured_from_the_answer_date(
    world, local_offset
):
    # The server's Date and reset are 59 minutes apart; the local clock is
    # wrong by ``local_offset``, within the allowed 300 seconds. The wait
    # does not depend on the local clock.
    server_now = NOW - local_offset
    error = limit(
        {
            "Date": email.utils.formatdate(server_now, usegmt=True),
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(int(server_now) + 59 * 60),
        }
    )
    api = world([error, Response({"n": 1})])
    assert waiting_read(PATH) == {"n": 1}
    assert api.sleeps == [3550.0]


@pytest.mark.parametrize("date", [None, "not a date", "Wed, 21 Oct 2037 07:28:00"])
def test_without_a_usable_date_the_local_clock_measures_the_distance(world, date):
    headers = {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR}
    if date is not None:
        headers["Date"] = date
    api = world([limit(headers), Response({"n": 1})])
    assert waiting_read(PATH) == {"n": 1}
    assert api.sleeps == [3550.0]


@pytest.mark.parametrize("local_offset", [-7200, -1800, -301, 301, 1800, 7200])
def test_a_date_that_does_not_fit_the_local_clock_is_not_waited_for(
    world, capsys, local_offset
):
    """Review finding: with a ``Date`` 30 minutes behind and a reset 59
    minutes after it, the computed wait leaves the true window. No wait is
    computed from an answer whose clock differs from the runner clock."""
    assert admission._RESET_WAIT_MAX_CLOCK_SKEW_SECONDS == 300.0
    server_now = NOW - local_offset
    error = limit(
        {
            "Date": email.utils.formatdate(server_now, usegmt=True),
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(int(server_now) + 59 * 60),
        }
    )
    api = world([error, Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError) as caught:
        waiting_read(PATH)
    assert caught.value is not None and caught.value.code == 403
    assert api.sleeps == [] and len(api.requests) == 1
    assert admission._reset_waits.started == 0
    assert "does not fit the local clock" in capsys.readouterr().err


def test_a_date_of_1970_is_not_waited_for(world):
    """Review finding: ``Date`` of the epoch with reset epoch 3600 gave a
    sleep of 3611 seconds."""
    error = limit(
        {
            "Date": email.utils.formatdate(0, usegmt=True),
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": "3600",
        }
    )
    api = world([error, Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError):
        waiting_read(PATH)
    assert api.sleeps == [] and admission._reset_waits.started == 0


@pytest.mark.parametrize("reset_before", [301, 3600, 10**9])
def test_a_reset_long_before_the_answer_is_not_waited_for(world, reset_before):
    # The short budget of the process is spent, so the ordinary retry (which
    # would be 3 seconds) is not available: only the reset wait could run.
    error = limit(
        {
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(int(NOW) - reset_before),
        }
    )
    api = world([error, Response({"never": "read"})])
    admission._reset_waits.waited = 899.0
    with pytest.raises(urllib.error.HTTPError):
        waiting_read(PATH)
    assert api.sleeps == [] and admission._reset_waits.started == 0


def test_a_reset_just_before_the_answer_waits_the_margin_only(world):
    error = limit(
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": str(int(NOW) - 60)}
    )
    api = world([error, Response(1)])
    admission._reset_waits.waited = 899.0
    assert waiting_read(PATH) == 1
    assert api.sleeps == [10.0] and admission._reset_waits.started == 1


def test_a_date_far_before_the_reset_cannot_lengthen_the_wait_past_the_cap(world):
    error = limit(
        {
            "Date": email.utils.formatdate(NOW - 10 * HOUR, usegmt=True),
            "X-RateLimit-Remaining": "0",
            "X-RateLimit-Reset": str(int(NOW) + 60),
        }
    )
    api = world([error, Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError):
        waiting_read(PATH)
    assert api.sleeps == []


def test_a_second_primary_refusal_after_the_wait_fails_closed(world, capsys):
    # After the wait the first read is refused again, with a reset 2 s away.
    # It is not waited for, not even as an ordinary retry.
    api = world(
        [
            primary_limit(reset_in=59 * 60),
            primary_limit(reset_in=59 * 60 + 12),
            Response({"never": "read"}),
        ]
    )
    with pytest.raises(urllib.error.HTTPError) as caught:
        waiting_read(PATH)
    assert caught.value.code == 403 and caught.value.read() == LIMIT_BODY
    assert api.sleeps == [3550.0] and len(api.requests) == 2
    assert admission._reset_waits.started == 1
    assert admission._reset_waits.thread is None
    lines = capsys.readouterr().err.splitlines()
    assert len(lines) == 3
    assert (
        "attempt 1 of 4; the reset was already waited for once in this "
        "process, not retried; x-ratelimit-limit=60 x-ratelimit-remaining=0 "
        in lines[2]
    )


def test_one_process_waits_for_the_reset_once_over_all_its_decisions(world):
    api = world(
        [
            primary_limit(reset_in=30 * 60),
            Response(1),
            Response(2),
            primary_limit(reset_in=31 * 60),
            Response({"never": "read"}),
        ]
    )
    assert waiting_read(PATH) == 1
    assert waiting_read(PATH) == 2
    with pytest.raises(urllib.error.HTTPError):
        waiting_read(PATH)
    assert api.sleeps == [1810.0] and len(api.requests) == 4


def test_the_short_retries_still_work_after_the_wait(world):
    api = world(
        [
            primary_limit(reset_in=59 * 60),
            http_error(503, "Service Unavailable"),
            Response({"n": 3}),
        ]
    )
    assert waiting_read(PATH) == {"n": 3}
    assert api.sleeps == [3550.0, 2.0]
    assert admission._reset_waits.waited == 2.0


def test_a_secondary_limit_after_the_wait_is_still_an_ordinary_retry(world):
    api = world(
        [
            primary_limit(reset_in=59 * 60),
            http_error(429, "Too Many Requests", {"Retry-After": "4"}),
            Response({"n": 3}),
        ]
    )
    assert waiting_read(PATH) == {"n": 3}
    assert api.sleeps == [3550.0, 4.0]


def test_a_read_outside_a_decision_does_not_wait_for_the_reset(world, capsys):
    # The content merge guard and every other direct caller: as before.
    api = world([primary_limit(reset_in=59 * 60), Response({"never": "read"})])
    with pytest.raises(urllib.error.HTTPError):
        admission.github_json(PATH)
    assert api.sleeps == [] and admission._reset_waits.started == 0
    assert "beyond the bound of one read, not retried" in capsys.readouterr().err


def test_the_reset_wait_is_used_when_the_short_budget_of_the_process_is_spent(
    world, monkeypatch
):
    api = world([primary_limit(reset_in=30), Response({"n": 1})])
    monkeypatch.setattr(admission._reset_waits, "waited", 890.0)
    assert waiting_read(PATH) == {"n": 1}
    assert api.sleeps == [40.0]
    assert (
        admission._reset_waits.started == 1 and admission._reset_waits.waited == 890.0
    )


def test_an_interrupted_wait_is_used_up(world, monkeypatch):
    world([primary_limit(reset_in=59 * 60), Response({"never": "read"})])

    def interrupted(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(admission.time, "sleep", interrupted)
    with pytest.raises(KeyboardInterrupt):
        waiting_read(PATH)
    assert admission._reset_waits.started == 1
    assert admission._reset_waits.thread is None


def test_the_reset_wait_does_not_need_an_attempt_of_the_read(world, capsys):
    """Review finding: three 503 answers, then the primary limit on the
    fourth attempt, failed at once with "attempts used up". The wait for the
    reset restarts the decision; it is not another attempt of the read."""
    errors = [http_error(503, "Service Unavailable") for _ in range(3)]
    api = world([*errors, primary_limit(reset_in=59 * 60), Response({"n": 1})])
    assert waiting_read(PATH) == {"n": 1}
    # The clock moved 14 s in the three backoffs: 3526 s to the reset.
    assert api.sleeps == [2.0, 4.0, 8.0, 3536.0]
    assert admission._reset_waits.started == 1 and len(api.requests) == 5
    assert "attempts used up" not in capsys.readouterr().err


def test_a_near_reset_on_the_last_attempt_is_the_reset_wait_too(world):
    errors = [http_error(503, "Service Unavailable") for _ in range(3)]
    api = world([*errors, primary_limit(reset_in=30), Response({"n": 1})])
    assert waiting_read(PATH) == {"n": 1}
    assert api.sleeps == [2.0, 4.0, 8.0, 26.0]
    assert admission._reset_waits.started == 1


def test_attempts_used_up_still_end_a_read_that_may_not_wait(world, capsys):
    # The same answers outside a decision that may wait: no wait, as before.
    errors = [http_error(503, "Service Unavailable") for _ in range(3)]
    api = world([*errors, primary_limit(reset_in=59 * 60), Response({"never": 1})])
    with pytest.raises(urllib.error.HTTPError) as caught:
        admission.github_json_single_read(PATH)
    assert caught.value.code == 403
    assert api.sleeps == [2.0, 4.0, 8.0]
    assert admission._reset_waits.started == 0
    assert "attempts used up, not retried" in capsys.readouterr().err


def test_a_last_attempt_that_is_not_the_primary_limit_is_never_waited_for(world):
    errors = [http_error(503, "Service Unavailable") for _ in range(4)]
    api = world([*errors, Response({"never": 1})])
    with pytest.raises(urllib.error.HTTPError) as caught:
        waiting_read(PATH)
    assert caught.value.code == 503 and api.sleeps == [2.0, 4.0, 8.0]


# --- the passes of one decision ----------------------------------------------


def test_a_decision_is_decided_by_reads_of_one_pass_only(world):
    """The pass that waited is dropped whole: its earlier reads decide nothing."""
    api = world(
        [
            Response("before-1"),
            primary_limit(reset_in=59 * 60),
            Response("after-1"),
            Response("after-2"),
        ]
    )
    passes = []

    def decide():
        seen = []
        passes.append(seen)
        seen.append(admission.github_json(PATH))
        seen.append(admission.github_json(PATH))
        return list(seen)

    assert admission._read_at_one_moment(decide, "test", may_wait_for_reset=True) == [
        "after-1",
        "after-2",
    ]
    assert passes == [["before-1"], ["after-1", "after-2"]]
    assert api.sleeps == [3550.0] and api.requests == [URL] * 4


def test_the_restart_cannot_be_taken_for_a_refusal_or_a_failed_read(world):
    world([primary_limit(reset_in=59 * 60), Response("after")])
    assert not issubclass(admission._ReadsRestart, Exception)

    def decide():
        try:
            return admission.github_json(PATH)
        except Exception as exc:  # noqa: BLE001 - what a careless caller does
            raise admission.AdmissionError("read failed") from exc

    assert (
        admission._read_at_one_moment(decide, "test", may_wait_for_reset=True)
        == "after"
    )


def test_a_decision_runs_at_most_three_passes(world, capsys):
    # Pass 1 waited in short retries, pass 2 waited for the reset, pass 3
    # waited in short retries again: refused, and nothing is read after it.
    def slow():
        return http_error(429, "Too Many Requests", {"Retry-After": "30"})

    api = world(
        [
            slow(),
            Response(1),
            primary_limit(reset_in=59 * 60),
            slow(),
            Response(3),
            Response({"never": "read"}),
        ]
    )
    with pytest.raises(
        admission.AdmissionError, match="test reads could not be taken at one moment"
    ):
        admission._read_at_one_moment(
            lambda: admission.github_json(PATH),
            "test",
            rerun_after_retries=True,
            may_wait_for_reset=True,
        )
    # The clock moved 30 s before the limit answer: 3510 s to the reset.
    assert api.sleeps == [30.0, 3520.0, 30.0] and len(api.requests) == 5
    assert admission._reset_waits.thread is None


def test_the_third_pass_is_used_when_it_did_not_wait(world):
    api = world(
        [
            http_error(429, "Too Many Requests", {"Retry-After": "30"}),
            Response(1),
            primary_limit(reset_in=59 * 60),
            Response(3),
        ]
    )
    assert (
        admission._read_at_one_moment(
            lambda: admission.github_json(PATH),
            "test",
            rerun_after_retries=True,
            may_wait_for_reset=True,
        )
        == 3
    )
    assert api.sleeps == [30.0, 3520.0]


def test_a_restart_without_end_is_refused(world):
    # No real read can do this (one process waits for the reset once). The
    # pass bound still holds for a reader that restarts every time.
    world([])
    calls = []

    def restarts():
        calls.append(1)
        raise admission._ReadsRestart

    with pytest.raises(admission.AdmissionError, match="at one moment"):
        admission._read_at_one_moment(restarts, "test", may_wait_for_reset=True)
    assert len(calls) == admission._ONE_MOMENT_MAX_PASSES


def test_a_refusal_ends_the_decision_and_closes_the_wait_scope(world):
    world([])

    def refuses():
        assert admission._reset_waits.thread == threading.get_ident()
        raise admission.AdmissionError("refused")

    with pytest.raises(admission.AdmissionError, match="refused"):
        admission._read_at_one_moment(refuses, "test", may_wait_for_reset=True)
    assert admission._reset_waits.thread is None


def test_a_decision_inside_a_decision_is_refused(world):
    world([Response({"never": "read"})])

    def nested():
        return waiting_read(PATH)

    with pytest.raises(admission.AdmissionError, match="nested in another decision"):
        admission._read_at_one_moment(nested, "test", may_wait_for_reset=True)
    assert admission._reset_waits.thread is None


def test_a_5xx_never_gets_the_reset_wait_when_the_short_budget_is_spent(
    world, monkeypatch
):
    # Only a rate-limit answer can be the primary limit, whatever its headers.
    error = limit(
        {"X-RateLimit-Remaining": "0", "X-RateLimit-Reset": FAR},
        code=503,
        reason="Service Unavailable",
    )
    api = world([error, Response({"never": "read"})])
    monkeypatch.setattr(admission._reset_waits, "waited", 899.0)
    with pytest.raises(urllib.error.HTTPError):
        waiting_read(PATH)
    assert api.sleeps == [] and admission._reset_waits.started == 0


def test_without_the_rerun_rule_a_pass_that_retried_is_used(world):
    # The admission and the single read: only the wait for the reset restarts.
    api = world(
        [http_error(429, "Too Many Requests", {"Retry-After": "30"}), Response(1)]
    )
    assert admission._read_at_one_moment(lambda: admission.github_json(PATH), "t") == 1
    assert api.sleeps == [30.0] and len(api.requests) == 2


def test_a_read_on_another_thread_does_not_wait_for_the_reset(world):
    """The wait belongs to the thread of the decision, not to the process."""
    api = world([primary_limit(reset_in=59 * 60), Response({"never": "read"})])
    caught = []

    def other_thread():
        try:
            admission.github_json(PATH)
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            caught.append(exc)

    def decide():
        thread = threading.Thread(target=other_thread)
        thread.start()
        thread.join()
        return "decided"

    assert (
        admission._read_at_one_moment(decide, "test", may_wait_for_reset=True)
        == "decided"
    )
    (error,) = caught
    assert isinstance(error, urllib.error.HTTPError) and error.code == 403
    assert api.sleeps == [] and admission._reset_waits.started == 0


def test_two_loaded_copies_of_the_file_share_the_one_wait(world, monkeypatch):
    """The provisioner and the preflight load this file by path. A copy that
    is loaded beside the package module must not get a wait of its own."""
    api = world(
        [
            primary_limit(reset_in=30 * 60),
            Response(1),
            primary_limit(reset_in=30 * 60),
            Response({"never": "read"}),
        ]
    )
    spec = importlib.util.spec_from_file_location("_second_copy", admission.__file__)
    copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, copy)
    spec.loader.exec_module(copy)
    assert copy is not admission and copy._reset_waits is admission._reset_waits
    assert waiting_read(PATH) == 1
    assert admission._reset_waits.started == 1
    # The copy reads through the same scripted ``urllib`` and clock.
    with pytest.raises(urllib.error.HTTPError):
        copy._read_at_one_moment(
            lambda: copy.github_json(PATH), "test", may_wait_for_reset=True
        )
    assert api.sleeps == [1810.0] and len(api.requests) == 3


def test_a_rate_limit_answer_without_a_reset_cannot_be_waited_for():
    error = limit({"X-RateLimit-Remaining": "0"})
    with pytest.raises(admission.AdmissionError, match="states no reset"):
        admission._reset_wait_seconds(error)


def test_a_decision_of_another_loaded_copy_is_nested_too(world, monkeypatch):
    """The open decision is known to every loaded copy of the file."""
    world([Response({"never": "read"})])
    spec = importlib.util.spec_from_file_location("_other_copy", admission.__file__)
    copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, copy)
    spec.loader.exec_module(copy)
    with pytest.raises(copy.AdmissionError, match="nested in another decision"):
        admission._read_at_one_moment(
            lambda: copy.github_json_single_read(PATH), "test"
        )
    assert admission._reset_waits.thread is None


def test_a_plain_read_of_another_copy_does_not_wait_inside_a_decision(
    world, monkeypatch
):
    """Only the copy whose decision is open may wait: it catches the restart."""
    api = world([primary_limit(reset_in=59 * 60), Response({"never": "read"})])
    spec = importlib.util.spec_from_file_location("_plain_copy", admission.__file__)
    copy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, copy)
    spec.loader.exec_module(copy)
    with pytest.raises(urllib.error.HTTPError) as caught:
        admission._read_at_one_moment(
            lambda: copy.github_json(PATH), "test", may_wait_for_reset=True
        )
    assert caught.value.code == 403
    assert api.sleeps == [] and admission._reset_waits.started == 0
    assert admission._decision_open is False


def test_no_read_sends_a_credential_also_across_the_retry_and_the_wait(
    world, monkeypatch
):
    """Every attempt (short retry, reset wait, read again) is anonymous."""
    for name in ("GITHUB_TOKEN", "GH_TOKEN", "AXIOM_REPO_TOKEN"):
        monkeypatch.setenv(name, "ghp_" + "x" * 36)
    api = world(
        [
            primary_limit(reset_in=5),
            primary_limit(reset_in=59 * 60),
            Response({"n": 3}),
        ]
    )
    headers = []
    scripted = api.open

    def open_and_record(request, timeout):
        headers.append({name.lower(): value for name, value in request.header_items()})
        return scripted(request, timeout)

    monkeypatch.setattr(api, "open", open_and_record)
    assert waiting_read(PATH) == {"n": 3}
    assert len(headers) == 3
    for sent in headers:
        assert "authorization" not in sent
        assert not any("ghp_" in value for value in sent.values())
        assert set(sent) == {"accept", "x-github-api-version", "user-agent"}
