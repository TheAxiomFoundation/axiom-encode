"""The trusted review status: the reader, the ledger and the publication plan.

No test reaches GitHub: the API is a scripted function.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_record as crr
from axiom_encode import candidate_review_status as crs
from tests import test_auto_promotion_gate as gate_cases
from tests import test_candidate_review_record as records

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "publish_candidate_review.py"
_spec = importlib.util.spec_from_file_location("_publish_candidate_review", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

REPOSITORY = "TheAxiomFoundation/rulespec-us"
HEAD = "b" * 40
PUBLISHER_ID = gate_cases.PUBLISHER_ID
PUBLISHER = gate_cases.PUBLISHER
CITATION = gate_cases.CITATION
MODULE = gate_cases.MODULE
COMPANION = gate_cases.COMPANION
record = gate_cases.record


@pytest.fixture
def enrolled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})


def entry(**changes: object) -> dict:
    base = {
        "context": gate.REVIEW_STATUS_CONTEXT,
        "state": "success",
        "description": "records-sha256:" + "3" * 64,
        "creator": {"id": PUBLISHER_ID, "login": PUBLISHER, "type": "User"},
    }
    base.update(changes)
    return base


def pages(*lists: object):
    served = list(lists)
    seen: list[str] = []

    def fetch(path: str) -> object:
        seen.append(path)
        reply = served.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    fetch.seen = seen  # type: ignore[attr-defined]
    return fetch


# --- The reader ----------------------------------------------------------------


def test_one_short_page_is_complete_and_uses_the_list_endpoint() -> None:
    fetch = pages([entry()])
    statuses, complete = crs.read_statuses(fetch, REPOSITORY, HEAD)
    assert complete is True
    assert statuses == (
        gate.CommitStatus(
            context=gate.REVIEW_STATUS_CONTEXT,
            state="success",
            description="records-sha256:" + "3" * 64,
            creator_id=PUBLISHER_ID,
            creator_login=PUBLISHER,
            creator_type="User",
        ),
    )
    assert fetch.seen == [
        f"/repos/{REPOSITORY}/commits/{HEAD}/statuses?per_page=100&page=1"
    ]
    # Never the combined endpoint, which hides an earlier failed review.
    assert not any(path.endswith("/status") for path in fetch.seen)


def test_an_empty_list_is_complete() -> None:
    assert crs.read_statuses(pages([]), REPOSITORY, HEAD) == ((), True)


def test_a_full_page_is_followed_by_the_next() -> None:
    fetch = pages([entry()] * 100, [entry(state="failure")])
    statuses, complete = crs.read_statuses(fetch, REPOSITORY, HEAD)
    assert complete is True
    assert len(statuses) == 101
    assert statuses[-1].state == "failure"
    assert fetch.seen[1].endswith("page=2")


def test_a_deleted_creator_is_a_status_with_no_identity() -> None:
    statuses, complete = crs.read_statuses(
        pages([entry(creator=None)]), REPOSITORY, HEAD
    )
    assert complete is True
    assert statuses[0].creator_id is None


BAD_READS = [
    (RuntimeError("rate limit"),),
    ({"message": "Not Found"},),
    (None,),
    ("[]",),
    ([entry(), "x"],),
    ([entry(context=None)],),
    ([entry(state=1)],),
    ([entry(description=["x"])],),
    ([entry(creator="someone")],),
    ([entry()] * 101, []),
    (tuple([entry()]),),
    ([entry()] * 100, RuntimeError("second page")),
    # More than the bound of pages: a flood.
    tuple([entry()] * 100 for _ in range(crs.MAX_STATUS_PAGES)),
]


@pytest.mark.parametrize("served", BAD_READS)
def test_each_incomplete_read_says_so(served: tuple) -> None:
    fetch = pages(*served)
    _, complete = crs.read_statuses(fetch, REPOSITORY, HEAD)
    assert complete is False
    assert len(fetch.seen) <= crs.MAX_STATUS_PAGES


def test_an_incomplete_read_refuses_in_the_gate(
    enrolled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    good = entry(description=gate_cases.description(gate_cases.unit()))
    statuses, complete = crs.read_statuses(pages([good]), REPOSITORY, HEAD)
    assert gate.decide(
        gate_cases.facts(statuses=statuses, statuses_complete=complete)
    ) == gate.Decision(True, ())
    # Complete statuses of another account: only the page bound stops them.
    other = {"id": 7, "login": "contributor", "type": "User"}
    flood = tuple([good] + [entry(creator=other)] * 99 for _ in range(3))
    statuses, complete = crs.read_statuses(pages(*flood), REPOSITORY, HEAD)
    decision = gate.decide(
        gate_cases.facts(statuses=statuses, statuses_complete=complete)
    )
    assert decision.dispatch is False


# --- The plan ------------------------------------------------------------------


def committed(rec: dict | None = None) -> crs.CommittedUnit:
    rec = rec or record()
    return crs.CommittedUnit(
        citation=rec["citation"],
        module_path=rec["rulespec_path"],
        module_sha256=rec["reviewed"]["rulespec_sha256"],
        companion_sha256=rec["reviewed"]["companion_sha256"],
    )


SECOND_RULE = records.RULE.replace(b"rules: []", b"rules: [] # second")


def second_record(output: str = records.PASS) -> dict:
    """A review of the second unit, of other bytes than the first.

    Two units with the same bytes are the same content: the ledger publishes
    one review for it.
    """

    with tempfile.TemporaryDirectory() as folder:
        return records.make_record(
            Path(folder),
            output=output,
            citation=gate_cases.SECOND_CITATION,
            rulespec_path=gate_cases.SECOND,
            rule=SECOND_RULE,
            encoder_version=gate_cases.VERSION,
        )


def plan(**changes: object) -> crs.Publication:
    arguments: dict[str, object] = {
        "publisher": crs.Publisher(PUBLISHER_ID, PUBLISHER, "User"),
        "units": [committed()],
        "records": [record()],
        "body_records": [record()],
        "statuses": (),
        "statuses_complete": True,
        "ledger": crs.empty_ledger(),
    }
    arguments.update(changes)
    return crs.plan_publication(**arguments)  # type: ignore[arg-type]


def test_nobody_is_enrolled_so_nothing_is_published() -> None:
    assert dict(gate.TRUSTED_REVIEW_PUBLISHERS) == {}
    with pytest.raises(crs.PublishRefused, match="not an enrolled"):
        plan()


def test_a_passed_review_plans_one_success_status(enrolled: None) -> None:
    publication = plan()
    assert publication.payload == {
        "context": "axiom/candidate-review",
        "state": "success",
        "description": gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest([record()]),
    }
    assert len(publication.payload["description"]) <= 140
    assert publication.ledger["entries"] == [
        {
            "citation": CITATION,
            "module_path": MODULE,
            "module_sha256": gate_cases.MODULE_SHA,
            "companion_sha256": gate_cases.COMPANION_SHA,
            "encoder_version": gate_cases.VERSION,
            "record_sha256": crr.record_sha256(record()),
            "status": "passed",
        }
    ]


def test_the_planned_status_is_the_one_the_gate_accepts(
    enrolled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    payload = plan().payload
    listed = entry(state=payload["state"], description=payload["description"])
    statuses, complete = crs.read_statuses(pages([listed]), REPOSITORY, HEAD)
    assert gate.decide(
        gate_cases.facts(statuses=statuses, statuses_complete=complete)
    ) == gate.Decision(True, ())


def test_a_failed_review_is_published_as_failure(enrolled: None) -> None:
    failed = record(output=records.FAIL)
    publication = plan(records=[failed], body_records=[failed])
    assert publication.payload["state"] == "failure"
    assert publication.ledger["entries"][0]["status"] == "failed"


def test_two_units_are_digested_in_module_path_order(enrolled: None) -> None:
    second = second_record()
    both = [second, record()]
    publication = plan(
        units=[committed(second), committed()], records=both, body_records=both
    )
    assert publication.payload["description"] == (
        gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest([record(), second])
    )


def _other_bytes() -> crs.CommittedUnit:
    return crs.CommittedUnit(CITATION, MODULE, "9" * 64, gate_cases.COMPANION_SHA)


def _other_companion() -> crs.CommittedUnit:
    return crs.CommittedUnit(CITATION, MODULE, gate_cases.MODULE_SHA, "9" * 64)


def _malformed() -> dict:
    edited = record()
    edited["status"] = "PASSED"
    return edited


def _unjudged() -> dict:
    edited = record()
    edited["findings"][0]["severity"] = []
    return edited


TRUSTED = gate.CommitStatus(
    gate.REVIEW_STATUS_CONTEXT, "failure", None, PUBLISHER_ID, PUBLISHER, "User"
)

BAD_PLANS = [
    ({"publisher": crs.Publisher(7, "contributor", "User")}, "not an enrolled"),
    ({"publisher": crs.Publisher(PUBLISHER_ID, "other", "User")}, "not an enrolled"),
    ({"publisher": crs.Publisher(PUBLISHER_ID, PUBLISHER, "Bot")}, "not an enrolled"),
    ({"publisher": crs.Publisher(True, PUBLISHER, "User")}, "not an enrolled"),
    ({"units": []}, "holds 1 to"),
    ({"units": lambda: [committed(), committed()]}, "same module"),
    (
        {
            "units": lambda: [
                committed(),
                crs.CommittedUnit(
                    gate_cases.SECOND_CITATION,
                    MODULE.replace("statutes", "Statutes"),
                    gate_cases.MODULE_SHA,
                    gate_cases.COMPANION_SHA,
                ),
            ]
        },
        "same module",
    ),
    (
        {
            "units": lambda: [
                committed(),
                crs.CommittedUnit(
                    CITATION.replace("statute", "Statute"),
                    gate_cases.SECOND,
                    gate_cases.MODULE_SHA,
                    gate_cases.COMPANION_SHA,
                ),
            ]
        },
        "same citation",
    ),
    (
        {
            "units": lambda: [
                committed(),
                crs.CommittedUnit(
                    gate_cases.SECOND_CITATION,
                    MODULE.replace(".yaml", ".TEST.yaml"),
                    gate_cases.MODULE_SHA,
                    gate_cases.COMPANION_SHA,
                ),
            ]
        },
        "same module",
    ),
    ({"statuses_complete": False}, "not completely read"),
    ({"statuses_complete": None}, "not completely read"),
    ({"statuses_complete": 1}, "not completely read"),
    ({"units": lambda: [committed()] * 7}, "holds 1 to"),
    (
        {
            "records": lambda: [record(version="0.2.1")],
            "body_records": lambda: [record(version="0.2.1")],
        },
        "older than",
    ),
    (
        {
            "units": [
                crs.CommittedUnit(
                    "us-ks/statute/x",
                    MODULE,
                    gate_cases.MODULE_SHA,
                    gate_cases.COMPANION_SHA,
                )
            ]
        },
        "for another citation",
    ),
    # One status for one head: also after a failed review.
    ({"statuses": (TRUSTED,)}, "already has a review status"),
    ({"records": []}, "exactly one plain JSON review record"),
    ({"records": lambda: [record(), record()]}, "exactly one plain JSON review"),
    ({"records": [None]}, "exactly one plain JSON review record"),
    ({"records": lambda: [_malformed()]}, "malformed"),
    ({"records": lambda: [_unjudged()]}, "malformed"),
    (
        {"records": lambda: [record(gate_cases.SECOND_CITATION, gate_cases.SECOND)]},
        "no review record",
    ),
    ({"units": lambda: [_other_bytes()]}, "for other bytes"),
    ({"units": lambda: [_other_companion()]}, "for other bytes"),
    (
        {"units": [crs.CommittedUnit("us-ks/statute/x", MODULE, "1", "2")]},
        "for another citation",
    ),
    ({"body_records": []}, "does not show exactly these records"),
    (
        {"body_records": lambda: [record(output=records.FAIL)]},
        "does not show exactly these records",
    ),
    (
        {"body_records": lambda: [record(), record()]},
        "does not show exactly these records",
    ),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_PLANS)
def test_each_bad_plan_refuses(
    enrolled: None, changes: dict[str, object], reason: str
) -> None:
    built = {
        name: value() if callable(value) else value for name, value in changes.items()
    }
    with pytest.raises(crs.PublishRefused, match=reason):
        plan(**built)


@pytest.mark.parametrize("failed_first", [True, False])
def test_one_failed_unit_of_two_publishes_failure(
    enrolled: None, failed_first: bool
) -> None:
    """Whichever module path the failed unit has."""

    first = record(output=records.FAIL if failed_first else records.PASS)
    second = second_record(records.PASS if failed_first else records.FAIL)
    both = [first, second]
    publication = plan(
        units=[committed(first), committed(second)], records=both, body_records=both
    )
    assert publication.payload["state"] == "failure"


def test_the_plan_does_not_change_the_ledger_it_was_given(enrolled: None) -> None:
    ledger = crs.empty_ledger()
    publication = plan(ledger=ledger)
    assert ledger == crs.empty_ledger()
    assert len(publication.ledger["entries"]) == 1


def test_a_trusted_status_of_another_context_does_not_block(enrolled: None) -> None:
    other = gate.CommitStatus(
        "ci/other", "failure", None, PUBLISHER_ID, PUBLISHER, "User"
    )
    assert plan(statuses=(other,)).payload["state"] == "success"


def test_a_status_by_another_account_does_not_block_the_publisher(
    enrolled: None,
) -> None:
    forged = gate.CommitStatus(
        gate.REVIEW_STATUS_CONTEXT, "success", None, 7, "contributor", "User"
    )
    assert plan(statuses=(forged,)).payload["state"] == "success"


# --- The ledger ----------------------------------------------------------------


def test_the_same_record_is_published_again_for_a_new_head(enrolled: None) -> None:
    first = plan()
    again = plan(ledger=first.ledger)
    assert again.payload == first.payload
    assert again.ledger == first.ledger


def test_the_same_bytes_are_not_reviewed_twice(enrolled: None) -> None:
    """A failed review cannot be followed by a passed one for the same bytes."""

    failed = record(output=records.FAIL)
    first = plan(records=[failed], body_records=[failed])
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        plan(ledger=first.ledger)


@pytest.mark.parametrize("other", ["failed", "partial", "error"])
@pytest.mark.parametrize("passed_first", [True, False])
def test_a_passed_review_beside_another_result_is_not_published(
    enrolled: None, other: str, passed_first: bool
) -> None:
    """``count_reviews`` entered both; the order does not matter."""

    passed = crs._ledger_entry(record())
    worse = passed | {"status": other, "record_sha256": "a" * 64}
    ledger = crs.empty_ledger()
    ledger["entries"] = [passed, worse] if passed_first else [worse, passed]
    with pytest.raises(crs.PublishRefused, match="did not pass|already reviewed"):
        plan(ledger=ledger)
    # A result from before the floor does not count, as for one review.
    ledger["entries"] = [passed, worse | {"encoder_version": "0.2.1"}]
    assert plan(ledger=ledger).payload["state"] == "success"


def test_a_review_from_before_the_floor_does_not_count(enrolled: None) -> None:
    old = record(output=records.FAIL)
    ledger = crs.empty_ledger()
    stored = crs._ledger_entry(old)
    stored["encoder_version"] = "0.2.1"
    ledger["entries"].append(stored)
    assert plan(ledger=ledger).payload["state"] == "success"


def test_a_module_gets_a_bounded_number_of_reviews(enrolled: None) -> None:
    """A changed byte gives new bytes, not an unlimited number of reviews."""

    ledger = crs.empty_ledger()
    for index in range(crs.MAX_REVIEWS_PER_MODULE):
        stored = crs._ledger_entry(record(output=records.FAIL))
        stored["module_sha256"] = f"{index}" * 64
        ledger["entries"].append(stored)
        if index < crs.MAX_REVIEWS_PER_MODULE - 1:
            plan(ledger=copy.deepcopy(ledger))
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        plan(ledger=ledger)


def test_a_change_of_the_companion_alone_counts_as_a_version(enrolled: None) -> None:
    ledger = crs.empty_ledger()
    for index in range(crs.MAX_REVIEWS_PER_MODULE):
        stored = crs._ledger_entry(record(output=records.FAIL))
        stored["companion_sha256"] = f"{index}" * 64
        ledger["entries"].append(stored)
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        plan(ledger=ledger)


def _below_floor(index: int, **changes: str) -> dict:
    stored = crs._ledger_entry(record(output=records.FAIL))
    stored["encoder_version"] = "0.2.1"
    stored["module_sha256"] = f"{index}" * 64
    stored.update(changes)
    return stored


def test_reviews_from_before_the_floor_count_toward_the_cap(enrolled: None) -> None:
    ledger = crs.empty_ledger()
    ledger["entries"] = [_below_floor(i) for i in range(crs.MAX_REVIEWS_PER_MODULE)]
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        plan(ledger=ledger)


def test_a_new_review_of_known_bytes_after_the_floor_moved_is_not_a_new_version(
    enrolled: None,
) -> None:
    ledger = crs.empty_ledger()
    ledger["entries"] = [_below_floor(i) for i in range(crs.MAX_REVIEWS_PER_MODULE)]
    ledger["entries"][0]["module_sha256"] = gate_cases.MODULE_SHA
    assert plan(ledger=ledger).payload["state"] == "success"


BAD_LEDGERS = [
    "not json",
    "[]",
    json.dumps({"schema": "other", "entries": []}),
    json.dumps({"schema": crs.LEDGER_SCHEMA}),
    json.dumps({"schema": crs.LEDGER_SCHEMA, "entries": {}}),
    json.dumps({"schema": crs.LEDGER_SCHEMA, "entries": [{}]}),
    json.dumps({"schema": crs.LEDGER_SCHEMA, "entries": [], "extra": 1}),
    json.dumps(
        {
            "schema": crs.LEDGER_SCHEMA,
            "entries": [dict.fromkeys(sorted(crs._LEDGER_ENTRY_FIELDS | {"x"}), "a")],
        }
    ),
    json.dumps(
        {
            "schema": crs.LEDGER_SCHEMA,
            "entries": [dict.fromkeys(sorted(crs._LEDGER_ENTRY_FIELDS), 1)],
        }
    ),
]


@pytest.mark.parametrize("text", BAD_LEDGERS)
def test_a_ledger_of_another_shape_refuses(text: str) -> None:
    with pytest.raises(crs.PublishRefused):
        crs.load_ledger(text)


def test_a_ledger_round_trips() -> None:
    ledger = crs.empty_ledger()
    ledger["entries"].append(crs._ledger_entry(record()))
    assert crs.load_ledger(json.dumps(ledger)) == ledger


# --- The script ----------------------------------------------------------------


def checkout(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "rulespec"
    (repo / Path(MODULE).parent).mkdir(parents=True)
    (repo / MODULE).write_bytes(records.RULE)
    (repo / COMPANION).write_bytes(records.COMPANION)
    for command in (
        ["init", "-q"],
        ["add", "-A"],
        [
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@example.invalid",
            "commit",
            "-qm",
            "c",
        ],
    ):
        subprocess.run(["git", "-C", str(repo), *command], check=True)
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    return repo, head


def scripted_api(
    head: str,
    *,
    user: object = None,
    body: str | None = None,
    statuses: object = (),
    number: int = 3556,
    on_post: object = None,
    pull: dict | None = None,
    pull_reply: object = None,
):
    calls: list[tuple[str, str, dict | None]] = []

    def api(path: str, *, method: str = "GET", fields: dict | None = None) -> object:
        calls.append((method, path, fields))
        if path == "/user":
            if user is None:
                return {"id": PUBLISHER_ID, "login": PUBLISHER, "type": "User"}
            return user
        if "/pulls/" in path and pull_reply is not None:
            return pull_reply
        if "/pulls/" in path:
            shown = crr.render_blocks([record()]) if body is None else body
            return {
                "number": number,
                "state": "open",
                "head": {"sha": head, "repo": {"full_name": REPOSITORY}},
                "base": {"repo": {"full_name": REPOSITORY}},
                "body": shown,
            } | (pull or {})
        if "/commits/" in path:
            if isinstance(statuses, Exception):
                raise statuses
            return list(statuses)  # type: ignore[call-overload]
        if method == "POST":
            if on_post is not None:
                on_post()  # type: ignore[operator]
            return {"state": fields["state"]}  # type: ignore[index]
        raise AssertionError(path)

    api.calls = calls  # type: ignore[attr-defined]
    return api


def run(tmp_path: Path, api, head: str, repo: Path, rec: dict | None = None) -> dict:
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(rec or record()), encoding="utf-8")
    return script.publish(
        new_ledger=not (tmp_path / "ledger.json").exists(),
        repository=REPOSITORY,
        pull_request=3556,
        head=head,
        repo=repo,
        record_files=[record_file],
        ledger_path=tmp_path / "ledger.json",
        api=api,
    )


def test_the_script_refuses_before_it_reads_the_candidate_with_nobody_enrolled(
    tmp_path: Path,
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="not an enrolled"):
        run(tmp_path, api, head, repo)
    assert [call[1] for call in api.calls] == ["/user"]
    # The review is counted before the account is read; that is harmless.
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1


def test_the_script_posts_one_status_on_the_exact_head(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api(head)
    payload = run(tmp_path, api, head, repo)
    posts = [call for call in api.calls if call[0] == "POST"]
    assert posts == [("POST", f"/repos/{REPOSITORY}/statuses/{head}", payload)]
    assert payload["state"] == "success"
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert [item["module_path"] for item in ledger["entries"]] == [MODULE]


def test_the_ledger_holds_the_review_before_the_status_is_posted(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    seen: list[int] = []

    def on_post() -> None:
        text = (tmp_path / "ledger.json").read_text(encoding="utf-8")
        seen.append(len(crs.load_ledger(text)["entries"]))
        raise RuntimeError("the request failed")

    with pytest.raises(RuntimeError):
        run(tmp_path, scripted_api(head, on_post=on_post), head, repo)
    assert seen == [1]
    # The next run publishes the same record again.
    assert run(tmp_path, scripted_api(head), head, repo)["state"] == "success"


def test_the_script_uses_the_stored_ledger(enrolled: None, tmp_path: Path) -> None:
    """A second, different review of the same bytes is not published."""

    repo, head = checkout(tmp_path)
    failed = record(output=records.FAIL)
    body = crr.render_blocks([failed])
    assert run(tmp_path, scripted_api(head, body=body), head, repo, failed) == {
        "context": gate.REVIEW_STATUS_CONTEXT,
        "state": "failure",
        "description": gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest([failed]),
    }
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


@pytest.mark.parametrize("passed_first", [True, False])
def test_two_records_of_the_same_bytes_leave_no_way_to_success(
    enrolled: None, tmp_path: Path, passed_first: bool
) -> None:
    """The run with both refuses; the next run with the passed one alone too."""

    repo, head = checkout(tmp_path)
    both = [record(), record(output=records.FAIL)]
    if not passed_first:
        both.reverse()
    files = []
    for index, one in enumerate(both):
        files.append(tmp_path / f"both-{index}.json")
        files[-1].write_text(json.dumps(one), encoding="utf-8")
    api = scripted_api(head, body=crr.render_blocks([record()]))
    with pytest.raises(crs.PublishRefused):
        script.publish(
            repository=REPOSITORY,
            pull_request=3556,
            head=head,
            repo=repo,
            record_files=files,
            ledger_path=tmp_path / "ledger.json",
            api=api,
            new_ledger=True,
        )
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 2
    with pytest.raises(crs.PublishRefused, match="did not pass|already reviewed"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


def test_a_retry_of_the_one_passed_record_stays_safe(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)

    def broken() -> None:
        raise RuntimeError("no answer")

    with pytest.raises(RuntimeError, match="no answer"):
        run(tmp_path, scripted_api(head, on_post=broken), head, repo)
    before = (tmp_path / "ledger.json").read_bytes()
    assert run(tmp_path, scripted_api(head), head, repo)["state"] == "success"
    assert (tmp_path / "ledger.json").read_bytes() == before


def test_the_script_passes_the_statuses_of_the_head_to_the_plan(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api(head, statuses=[entry(state="failure")])
    with pytest.raises(crs.PublishRefused, match="already has a review status"):
        run(tmp_path, api, head, repo)
    api = scripted_api(head, statuses=RuntimeError("rate limit"))
    with pytest.raises(crs.PublishRefused, match="not completely read"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]
    # The review was made: it is counted although nothing was published.
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert [item["record_sha256"] for item in ledger["entries"]] == [
        crr.record_sha256(record())
    ]


def test_the_script_refuses_another_pull_request_number(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    with pytest.raises(crs.PublishRefused, match="could not be read"):
        run(tmp_path, scripted_api(head, number=7), head, repo)


def test_a_missing_ledger_is_not_silently_an_empty_one(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(record()), encoding="utf-8")
    arguments = {
        "repository": REPOSITORY,
        "pull_request": 3556,
        "head": head,
        "repo": repo,
        "record_files": [record_file],
        "ledger_path": tmp_path / "ledger.json",
    }
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="does not exist"):
        script.publish(api=api, **arguments)
    assert not [call for call in api.calls if call[0] == "POST"]
    script.publish(api=scripted_api(head), new_ledger=True, **arguments)
    with pytest.raises(crs.PublishRefused, match="exists already"):
        script.publish(api=scripted_api(head), new_ledger=True, **arguments)


def test_two_first_runs_at_once_do_not_both_publish(
    enrolled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed and a passed review of the same bytes, started together."""

    import threading

    repo, head = checkout(tmp_path)
    failed = record(output=records.FAIL)
    files = {}
    for name, rec in (("failed", failed), ("passed", record())):
        files[name] = tmp_path / f"{name}.json"
        files[name].write_text(json.dumps(rec), encoding="utf-8")
    barrier = threading.Barrier(2, timeout=10)
    real_flock = script.fcntl.flock

    def flock(handle: object, operation: int) -> None:
        # Both runs reach the lock before either takes it.
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        real_flock(handle, operation)

    monkeypatch.setattr(script.fcntl, "flock", flock)
    posts: list[str] = []
    errors: list[Exception] = []

    def one(name: str, rec: dict) -> None:
        api = scripted_api(head, body=crr.render_blocks([rec]))
        try:
            payload = script.publish(
                repository=REPOSITORY,
                pull_request=3556,
                head=head,
                repo=repo,
                record_files=[files[name]],
                ledger_path=tmp_path / "ledger.json",
                api=api,
                new_ledger=True,
            )
            posts.append(payload["state"])
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=one, args=("failed", failed)),
        threading.Thread(target=one, args=("passed", record())),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert len(posts) == 1
    assert len(errors) == 1
    assert "exists already" in str(errors[0])
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1


def test_the_command_line_passes_the_new_ledger_flag(
    enrolled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, head = checkout(tmp_path)
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(record()), encoding="utf-8")
    monkeypatch.setattr(script, "gh_api", scripted_api(head))
    arguments = [
        "--repository", REPOSITORY, "--pull-request", "3556", "--head", head,
        "--repo", str(repo), "--ledger", str(tmp_path / "ledger.json"),
        "--record", str(record_file),
    ]  # fmt: skip
    assert script.main(arguments) == 1
    assert script.main([*arguments, "--new-ledger"]) == 0
    assert (tmp_path / "ledger.json").exists()


def test_the_script_refuses_another_head_and_still_counts_the_review(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api("c" * 40)
    with pytest.raises(crs.PublishRefused, match="head is not this head"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1


@pytest.mark.parametrize(
    ("repository", "head", "reason"),
    [
        ("TheAxiomFoundation/rulespec-us-tn", None, "not a RuleSpec repository"),
        (REPOSITORY, "abc1234", "not a full commit SHA"),
    ],
)
def test_a_malformed_target_refuses_and_still_counts_the_review(
    enrolled: None, tmp_path: Path, repository: str, head: str | None, reason: str
) -> None:
    repo, real_head = checkout(tmp_path)
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(record()), encoding="utf-8")
    api = scripted_api(real_head)
    with pytest.raises(crs.PublishRefused, match=reason):
        script.publish(
            new_ledger=True,
            repository=repository,
            pull_request=3556,
            head=head or real_head,
            repo=repo,
            record_files=[record_file],
            ledger_path=tmp_path / "ledger.json",
            api=api,
        )
    assert api.calls == []
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1


def test_a_refused_publication_does_not_allow_a_second_review_of_the_bytes(
    enrolled: None, tmp_path: Path
) -> None:
    """A failed review is shown; the author pushes a new head before the
    publisher runs, then pushes the same bytes again. The second review of
    the same bytes is not published."""

    repo, head = checkout(tmp_path)
    failed = record(output=records.FAIL)
    shown = crr.render_blocks([failed])
    with pytest.raises(crs.PublishRefused, match="head is not this head"):
        run(tmp_path, scripted_api("c" * 40, body=shown), head, repo, failed)
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


def test_the_script_refuses_a_body_without_the_records(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api(head, body="prose only")
    with pytest.raises(crs.PublishRefused, match="does not show exactly"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


def test_the_script_refuses_bytes_that_changed_after_the_review(
    enrolled: None, tmp_path: Path
) -> None:
    repo, _ = checkout(tmp_path)
    (repo / MODULE).write_bytes(records.RULE + b"# changed\n")
    subprocess.run(
        [
            "git", "-C", str(repo), "-c", "user.name=t",
            "-c", "user.email=t@example.invalid", "commit", "-qam", "push",
        ],
        check=True,
    )  # fmt: skip
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="for other bytes"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


@pytest.mark.parametrize(
    ("repository", "head"),
    [
        ("someone/rulespec-us", "b" * 40),
        (REPOSITORY + "-x", "b" * 40),
        (REPOSITORY, "main"),
        (REPOSITORY, "b" * 39),
        (REPOSITORY, "b" * 41),
    ],
)
def test_the_script_refuses_other_targets_before_any_read(
    enrolled: None, tmp_path: Path, repository: str, head: str
) -> None:
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused):
        script.publish(
            repository=repository,
            pull_request=1,
            head=head,
            repo=tmp_path,
            record_files=[],
            ledger_path=tmp_path / "ledger.json",
            api=api,
        )
    assert api.calls == []


def test_the_command_line_reports_a_refusal_and_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(script, "gh_api", scripted_api("b" * 40))
    code = script.main(
        [
            "--repository", REPOSITORY, "--pull-request", "3556", "--head", "b" * 40,
            "--repo", str(tmp_path), "--ledger", str(tmp_path / "ledger.json"),
            "--record", str(tmp_path / "missing.json"),
        ]
    )  # fmt: skip
    assert code == 1
    assert "Review status not published" in capsys.readouterr().err


def test_no_workflow_runs_the_publisher() -> None:
    """The review machine's publisher, with its ledger, runs in no workflow.

    The App workflow plans with the same functions and refuses while no App is
    enrolled (``tests/test_candidate_review_app.py``).
    """

    planners = []
    for path in (REPO / ".github" / "workflows").glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        assert "publish_candidate_review" not in text, path.name
        assert "candidate_review_status" not in text, path.name
        if "plan_app_review_status" in text:
            planners.append(path.name)
    assert planners == ["candidate-review-publish.yml"]


# --- Review round 3 -----------------------------------------------------------


def test_a_body_record_equal_in_value_and_other_in_text_refuses(
    enrolled: None,
) -> None:
    """``9`` equals ``9.0`` in Python; the gate digests the text."""

    shown = json.loads(json.dumps(record()))
    changed = 0
    for group in ("calls", "reviewers"):
        for item in shown.get(group, []):
            if type(item.get("score")) is float and item["score"] == int(item["score"]):
                item["score"] = int(item["score"])
                changed += 1
    assert changed, "the fixture record holds no whole-number float"
    assert shown == record()
    with pytest.raises(crs.PublishRefused, match="does not show exactly"):
        plan(body_records=[shown])


@pytest.mark.parametrize(
    "creator",
    [
        {"id": PUBLISHER_ID},
        {"id": PUBLISHER_ID, "login": PUBLISHER},
        {"id": str(PUBLISHER_ID), "login": PUBLISHER, "type": "User"},
        {"login": PUBLISHER, "type": "User"},
        {"id": PUBLISHER_ID, "login": None, "type": "User"},
        {},
        [],
        "text",
    ],
)
def test_a_creator_whose_identity_cannot_be_read_makes_the_list_incomplete(
    creator: object,
) -> None:
    statuses, complete = crs.read_statuses(
        lambda path: [entry(creator=creator)], REPOSITORY, "b" * 40
    )
    assert complete is False and statuses == ()


@pytest.mark.parametrize(
    "change",
    [
        {"encoder_version": "garbage"},
        {"record_sha256": "x"},
        {"module_sha256": "A" * 64},
        {"companion_sha256": ""},
        {"status": "success"},
    ],
)
def test_a_ledger_entry_with_a_value_of_another_form_refuses(
    enrolled: None, change: dict
) -> None:
    ledger = plan().ledger
    ledger["entries"][0].update(change)
    with pytest.raises(crs.PublishRefused, match="another shape"):
        crs.load_ledger(json.dumps(ledger))


def test_a_ledger_with_one_entry_twice_refuses(enrolled: None) -> None:
    ledger = plan().ledger
    ledger["entries"].append(dict(ledger["entries"][0]))
    with pytest.raises(crs.PublishRefused, match="one entry twice"):
        crs.load_ledger(json.dumps(ledger))


@pytest.mark.parametrize(
    "pull",
    [
        {"state": "closed"},
        {"state": None},
        {"base": {"repo": {"full_name": "TheAxiomFoundation/rulespec-uk"}}},
        {"base": None},
        {"head": "fork"},
    ],
)
def test_the_script_refuses_a_closed_or_fork_candidate_and_counts_the_review(
    enrolled: None, tmp_path: Path, pull: dict
) -> None:
    repo, head = checkout(tmp_path)
    if pull.get("head") == "fork":
        pull = {"head": {"sha": head, "repo": {"full_name": "someone/rulespec-us"}}}
    api = scripted_api(head, pull=pull)
    with pytest.raises(crs.PublishRefused, match="not open with its head and base"):
        run(tmp_path, api, head, repo)
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1
    assert not [call for call in api.calls if call[0] == "POST"]


def test_the_lock_file_is_never_opened_through_a_link(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep", encoding="utf-8")
    (tmp_path / "ledger.json.lock").symlink_to(victim)
    with pytest.raises(OSError):
        run(tmp_path, scripted_api(head), head, repo)
    assert victim.read_text(encoding="utf-8") == "keep"


def test_a_linked_ledger_path_writes_the_one_ledger_file(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(record()), encoding="utf-8")
    link = tmp_path / "link.json"
    link.symlink_to(real / "ledger.json")
    script.publish(
        new_ledger=True,
        repository=REPOSITORY,
        pull_request=3556,
        head=head,
        repo=repo,
        record_files=[record_file],
        ledger_path=link,
        api=scripted_api(head),
    )
    assert link.is_symlink()
    assert (real / "ledger.json.lock").exists()
    assert len(crs.load_ledger(link.read_text(encoding="utf-8"))["entries"]) == 1


def test_the_lock_is_held_while_the_status_is_posted(
    enrolled: None, tmp_path: Path
) -> None:
    import fcntl

    repo, head = checkout(tmp_path)
    held: list[bool] = []

    def on_post() -> None:
        with open(tmp_path / "ledger.json.lock", "r+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)

    run(tmp_path, scripted_api(head, on_post=on_post), head, repo)
    assert held == [True]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"rulespec_path": 7}, "names no module path"),
        ({"citation": None}, "names no module path"),
        ({"rulespec_path": MODULE[:-5] + ".test.yaml"}, "not a module"),
        ({"rulespec_path": MODULE[:-5] + ".txt"}, "not a module"),
    ],
)
def test_the_script_refuses_a_record_that_names_no_module(
    enrolled: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change, reason
) -> None:
    repo, head = checkout(tmp_path)
    monkeypatch.setattr(
        crr, "load_record_file_text", lambda text: json.loads(text) | change
    )
    with pytest.raises(crs.PublishRefused, match=reason):
        run(tmp_path, scripted_api(head), head, repo)


# --- Review of the refresh (2026-12-20) ---------------------------------------


def test_a_status_entry_without_a_creator_makes_the_list_incomplete() -> None:
    """Absent is not ``null``: only ``null`` is a deleted account."""

    listed = entry()
    del listed["creator"]
    assert crs.read_statuses(pages([listed]), REPOSITORY, HEAD) == ((), False)


def _versions(citation: str, path: str) -> dict:
    ledger = crs.empty_ledger()
    for index in range(crs.MAX_REVIEWS_PER_MODULE):
        stored = crs._ledger_entry(record(citation, path, output=records.FAIL))
        stored["module_sha256"] = f"{index}" * 64
        ledger["entries"].append(stored)
    return ledger


@pytest.mark.parametrize(
    ("citation", "path"),
    [
        # Renamed, same citation.
        (CITATION, "us-ks/statutes/79-32-296a.yaml"),
        # Another letter case of the same path, another citation.
        ("us-ks/statute/79-32-999", MODULE.replace("statutes", "Statutes")),
    ],
)
def test_a_renamed_module_does_not_start_a_new_count(
    enrolled: None, citation: str, path: str
) -> None:
    ledger = _versions(citation, path)
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        plan(ledger=ledger)


def test_another_module_has_its_own_count(enrolled: None) -> None:
    ledger = _versions("us-ks/statute/79-32-999", "us-ks/statutes/79-32-999.yaml")
    assert plan(ledger=ledger).payload["state"] == "success"


def test_count_reviews_enters_each_well_formed_review_once() -> None:
    failed = record(output=records.FAIL)
    counted = crs.count_reviews(crs.empty_ledger(), [failed, failed, None, {}])
    assert counted["entries"] == [crs._ledger_entry(failed)]
    assert crs.count_reviews(counted, [failed]) == counted
    assert crs.load_ledger(json.dumps(counted)) == counted


def test_a_counted_second_review_of_the_same_bytes_is_not_published(
    enrolled: None,
) -> None:
    failed = record(output=records.FAIL)
    counted = crs.count_reviews(crs.empty_ledger(), [failed, record()])
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        plan(ledger=counted)
    # The first review of the bytes is still the one published again.
    again = plan(records=[failed], body_records=[failed], ledger=counted)
    assert again.payload["state"] == "failure"
    assert again.ledger == counted


def test_a_counted_fourth_version_is_refused_and_the_first_stays(
    enrolled: None,
) -> None:
    def version(index: int) -> dict:
        edited = record(output=records.FAIL)
        edited["reviewed"]["rulespec_sha256"] = f"{index}" * 64
        return edited

    later = [version(index) for index in range(1, crs.MAX_REVIEWS_PER_MODULE + 1)]
    ledger = crs.count_reviews(crs.empty_ledger(), [])
    ledger["entries"] = [crs._ledger_entry(record())] + [
        crs._ledger_entry(item) for item in later
    ]
    # The first version is still published again after a fourth was counted.
    assert plan(ledger=ledger).payload["state"] == "success"
    # The fourth version itself was counted, and is not published.
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        crs._ledger_step(ledger, later[-1])
    # The third is.
    assert crs._ledger_step(ledger, later[-2]) is None


def test_a_record_reader_that_raises_refuses_the_plan(
    enrolled: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_record: object) -> list[str]:
        raise TypeError("unhashable type: 'list'")

    # Building the record calls the reader too. Do it first, so the test passes
    # in a shard where no earlier test has cached the record.
    record()
    monkeypatch.setattr(crr, "record_issues", fail)
    with pytest.raises(crs.PublishRefused, match="was not judged"):
        plan()
    # And count_reviews enters no review that it cannot judge.
    assert crs.count_reviews(crs.empty_ledger(), [record()])["entries"] == []


@pytest.mark.parametrize("user", [[], "someone", 7])
def test_the_script_refuses_an_account_that_cannot_be_read(
    enrolled: None, tmp_path: Path, user: object
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api(head, user=user)
    with pytest.raises(crs.PublishRefused, match="account could not be read"):
        run(tmp_path, api, head, repo)
    assert [call[1] for call in api.calls] == ["/user"]


@pytest.mark.parametrize("reply", [[], "text", 3556])
def test_the_script_refuses_a_pull_request_that_cannot_be_read(
    enrolled: None, tmp_path: Path, reply: object
) -> None:
    repo, head = checkout(tmp_path)
    api = scripted_api(head, pull_reply=reply)
    with pytest.raises(crs.PublishRefused, match="could not be read"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


def test_the_script_refuses_a_damaged_record_block_in_the_body(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    damaged = crr.render_blocks([record()]).replace('{"calls"', '{"calls')
    api = scripted_api(head, body=damaged)
    with pytest.raises(crs.PublishRefused, match="not valid JSON"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


def test_a_review_is_counted_when_the_account_read_fails(
    enrolled: None, tmp_path: Path
) -> None:
    """A failed review is shown; ``/user`` fails (a rate limit); the same
    bytes on a new head get a passing review. It is not published."""

    repo, head = checkout(tmp_path)
    failed = record(output=records.FAIL)

    def no_account(
        path: str, *, method: str = "GET", fields: dict | None = None
    ) -> object:
        raise RuntimeError("HTTP 403: rate limit exceeded")

    with pytest.raises(RuntimeError, match="rate limit"):
        run(tmp_path, no_account, head, repo, failed)
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        run(tmp_path, api, head, repo)
    assert not [call for call in api.calls if call[0] == "POST"]


@pytest.mark.parametrize(
    ("citation", "path"),
    [
        (CITATION, "us-ks/statutes/79-32-296a.yaml"),
        ("us-ks/statute/79-32-999", MODULE.replace("statutes", "Statutes")),
        # Both changed: still the same content.
        ("us-ks/statute/79-32-999", "us-ks/statutes/79-32-999.yaml"),
    ],
)
def test_the_same_bytes_under_another_name_are_not_reviewed_again(
    enrolled: None, citation: str, path: str
) -> None:
    failed = crs._ledger_entry(record(citation, path, output=records.FAIL))
    ledger = crs.empty_ledger()
    ledger["entries"] = [failed]
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        plan(ledger=ledger)


def test_one_unreadable_record_file_does_not_leave_the_others_uncounted(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    good = tmp_path / "record.json"
    good.write_text(json.dumps(record(output=records.FAIL)), encoding="utf-8")
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="could not be read"):
        script.publish(
            new_ledger=True,
            repository=REPOSITORY,
            pull_request=3556,
            head=head,
            repo=repo,
            record_files=[broken, good, tmp_path / "missing.json"],
            ledger_path=tmp_path / "ledger.json",
            api=api,
        )
    assert api.calls == []
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1


def test_two_units_of_the_same_bytes_get_one_review(enrolled: None) -> None:
    """Two records of the same content in one head: the second is refused."""

    second = record(gate_cases.SECOND_CITATION, gate_cases.SECOND)
    both = [second, record()]
    with pytest.raises(crs.PublishRefused, match="already reviewed"):
        plan(units=[committed(second), committed()], records=both, body_records=both)


def test_a_chain_of_renames_stays_one_module(enrolled: None) -> None:
    """Each step changes the bytes and one of path and citation."""

    chain = [
        ("us-ks/statute/a", "us-ks/statutes/a.yaml"),
        ("us-ks/statute/a", "us-ks/statutes/b.yaml"),
        ("us-ks/statute/b", "us-ks/statutes/b.yaml"),
        ("us-ks/statute/b", "us-ks/statutes/c.yaml"),
    ]
    ledger = crs.empty_ledger()
    for index, (citation, path) in enumerate(chain[:-1]):
        stored = crs._ledger_entry(record(citation, path, output=records.FAIL))
        stored["module_sha256"] = f"{index}" * 64
        ledger["entries"].append(stored)
    last = record(*chain[-1], output=records.FAIL)
    last["reviewed"]["rulespec_sha256"] = "e" * 64
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        crs._ledger_step(ledger, last)


def test_a_new_path_with_the_citation_in_other_letter_case_stays_one_module(
    enrolled: None,
) -> None:
    """The gate compares citations in any letter case; so does the cap."""

    ledger = crs.empty_ledger()
    for index in range(crs.MAX_REVIEWS_PER_MODULE):
        stored = crs._ledger_entry(record(output=records.FAIL))
        stored["module_sha256"] = f"{index}" * 64
        ledger["entries"].append(stored)
    renamed = record(
        CITATION.replace("statute", "Statute"),
        "us-ks/statutes/k296.yaml",
        output=records.FAIL,
    )
    renamed["reviewed"]["rulespec_sha256"] = "e" * 64
    with pytest.raises(crs.PublishRefused, match="needs a person"):
        crs._ledger_step(ledger, renamed)


@pytest.mark.parametrize("status", sorted(crr.STATUSES | {crr.STATUS_ERROR}))
def test_the_ledger_reads_back_every_status_a_record_can_have(status: str) -> None:
    entry = crs._ledger_entry(record())
    entry["status"] = status
    ledger = {"schema": crs.LEDGER_SCHEMA, "entries": [entry]}
    assert crs.load_ledger(json.dumps(ledger)) == ledger


# --- A reviewed replacement: the record and its binding ----------------------


def replacement_binding(rec: dict | None = None, **changes: object) -> dict:
    """The fields of a replacement review binding the publisher can check."""
    from axiom_encode import reviewed_replacement_review as rrr

    rec = rec or record()
    binding = {
        "schema": rrr.BINDING_SCHEMA,
        "rulespec_path": rec["rulespec_path"],
        "base_commit": "c" * 40,
        "old": {"rulespec_sha256": "1" * 64, "companion_sha256": None},
        "new": {
            "rulespec_sha256": gate_cases.MODULE_SHA,
            "companion_sha256": gate_cases.COMPANION_SHA,
        },
        "replacement_check_sha256": "2" * 64,
        "behavior_change_record_sha256": None,
        "generator_sha256": "4" * 64,
        "context_schema": "axiom-encode/replacement-review-context/v1",
        "context_sha256": "5" * 64,
        "generalist_review_sha256": rrr.canonical_sha256(rec["generalist_review"]),
    }
    binding.update(changes)
    return binding


def test_a_replacement_status_names_the_record_and_the_binding(
    enrolled: None,
) -> None:
    binding = replacement_binding()
    publication = plan(replacement_binding=binding)
    description = publication.payload["description"]
    assert publication.payload["state"] == "success"
    assert description == (
        crs.REPLACEMENT_DESCRIPTION_PREFIX
        + crs.replacement_review_digest(record(), binding)
    )
    assert len(description) <= 140
    # Never the new-module digest of the same record, and another binding
    # gives another digest.
    assert description != plan().payload["description"]
    assert crs.replacement_review_digest(record(), binding) != (
        crs.replacement_review_digest(
            record(), replacement_binding(context_sha256="6" * 64)
        )
    )
    assert publication.ledger == plan().ledger


def test_the_replacement_digest_is_of_the_canonical_text() -> None:
    binding = replacement_binding()
    shuffled = json.loads(json.dumps(binding, sort_keys=False))
    assert crs.replacement_review_digest(record(), binding) == (
        crs.replacement_review_digest(copy.deepcopy(record()), shuffled)
    )


BAD_REPLACEMENT_PLANS = [
    ("another schema", lambda: replacement_binding(schema="other/v1")),
    ("another path", lambda: replacement_binding(rulespec_path=gate_cases.SECOND)),
    (
        "other new bytes",
        lambda: replacement_binding(
            new={"rulespec_sha256": "0" * 64, "companion_sha256": "0" * 64}
        ),
    ),
    ("another review", lambda: replacement_binding(generalist_review_sha256="0" * 64)),
    ("not JSON", lambda: {"schema": object()}),
    ("not an object", lambda: ["binding"]),
]


@pytest.mark.parametrize(
    "make",
    [make for _label, make in BAD_REPLACEMENT_PLANS],
    ids=[label for label, _make in BAD_REPLACEMENT_PLANS],
)
def test_a_binding_of_anything_else_is_not_published(enrolled: None, make) -> None:
    with pytest.raises(crs.PublishRefused, match="not the binding of this record"):
        plan(replacement_binding=make())


def test_a_replacement_status_is_for_one_unit(enrolled: None) -> None:
    second = second_record()
    both = [second, record()]
    with pytest.raises(crs.PublishRefused, match="exactly one unit"):
        plan(
            units=[committed(second), committed()],
            records=both,
            body_records=both,
            replacement_binding=replacement_binding(),
        )


def test_a_failed_replacement_review_has_no_binding_to_publish(enrolled: None) -> None:
    failed = record(output=records.FAIL)
    with pytest.raises(crs.PublishRefused, match="only for a passed review"):
        plan(
            records=[failed],
            body_records=[failed],
            replacement_binding=replacement_binding(failed),
        )


def test_the_script_publishes_a_replacement_digest(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(record()), encoding="utf-8")
    binding_file = tmp_path / "record.json.replacement-binding.json"
    binding = replacement_binding()
    binding_file.write_text(json.dumps(binding), encoding="utf-8")
    payload = script.publish(
        new_ledger=True,
        repository=REPOSITORY,
        pull_request=3556,
        head=head,
        repo=repo,
        record_files=[record_file],
        ledger_path=tmp_path / "ledger.json",
        api=scripted_api(head),
        replacement_binding_file=binding_file,
    )
    assert payload["description"] == (
        crs.REPLACEMENT_DESCRIPTION_PREFIX
        + crs.replacement_review_digest(record(), binding)
    )


def test_the_script_refuses_an_unreadable_binding_file(
    enrolled: None, tmp_path: Path
) -> None:
    repo, head = checkout(tmp_path)
    record_file = tmp_path / "record.json"
    record_file.write_text(json.dumps(record()), encoding="utf-8")
    binding_file = tmp_path / "binding.json"
    binding_file.write_text("{not json", encoding="utf-8")
    api = scripted_api(head)
    with pytest.raises(crs.PublishRefused, match="not readable JSON"):
        script.publish(
            new_ledger=True,
            repository=REPOSITORY,
            pull_request=3556,
            head=head,
            repo=repo,
            record_files=[record_file],
            ledger_path=tmp_path / "ledger.json",
            api=api,
            replacement_binding_file=binding_file,
        )
    assert not any(call[0] == "POST" for call in api.calls)
    # The review was made, so it counts.
    ledger = crs.load_ledger((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert len(ledger["entries"]) == 1
