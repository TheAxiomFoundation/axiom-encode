"""The automatic promotion gate: switched off, and every rule has a bad case."""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import tempfile
from pathlib import Path

import pytest

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import candidate_review_record, reviewed_pr_admission
from tests import test_candidate_review_record as records

ROOT = Path(__file__).resolve().parents[1]
PUBLISHER_ID = 4242
PUBLISHER = "review-publisher"
REPOSITORY = "TheAxiomFoundation/rulespec-us"
MAIN = "a" * 40
HEAD = "b" * 40
CITATION = "us-ks/statute/79-32-296"
MODULE = "us-ks/statutes/79-32-296.yaml"
COMPANION = "us-ks/statutes/79-32-296.test.yaml"
SECOND_CITATION = "us-ks/statute/79-32-297"
SECOND = "us-ks/statutes/79-32-297.yaml"
SECOND_TEST = "us-ks/statutes/79-32-297.test.yaml"
MODULE_SHA = records.sha(records.RULE)
COMPANION_SHA = records.sha(records.COMPANION)
VERSION = gate.REVIEW_MIN_ENCODER_VERSION


@functools.cache
def _record(citation: str, path: str, output: str, version: str) -> dict:
    """A real review record, reviewer scripted (no model call)."""

    with tempfile.TemporaryDirectory() as folder:
        return records.make_record(
            Path(folder),
            output=output,
            citation=citation,
            rulespec_path=path,
            encoder_version=version,
        )


def record(
    citation: str = CITATION,
    path: str = MODULE,
    *,
    output: str = records.PASS,
    version: str = VERSION,
) -> dict:
    return copy.deepcopy(_record(citation, path, output, version))


def unit(**changes: object) -> gate.Unit:
    base = gate.Unit(
        citation=CITATION,
        module_path=MODULE,
        companion_path=COMPANION,
        module_sha256=MODULE_SHA,
        companion_sha256=COMPANION_SHA,
        rule_count=3,
        record=record(),
    )
    return dataclasses.replace(base, **changes)


def second_unit(**changes: object) -> gate.Unit:
    return unit(
        citation=SECOND_CITATION,
        module_path=SECOND,
        companion_path=SECOND_TEST,
        record=record(SECOND_CITATION, SECOND),
        **changes,
    )


def description(*units: gate.Unit) -> str:
    ordered = sorted(units, key=lambda item: str(item.module_path))
    return gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest(
        [item.record for item in ordered]
    )


TWO_FILES = (
    gate.ChangedFile(MODULE, "added"),
    gate.ChangedFile(COMPANION, "added"),
)
FOUR_FILES = TWO_FILES + (
    gate.ChangedFile(SECOND, "added"),
    gate.ChangedFile(SECOND_TEST, "added"),
)


def status(**changes: object) -> gate.CommitStatus:
    base = gate.CommitStatus(
        context=gate.REVIEW_STATUS_CONTEXT,
        state="success",
        description=description(unit()),
        creator_id=PUBLISHER_ID,
        creator_login=PUBLISHER,
        creator_type="User",
    )
    return dataclasses.replace(base, **changes)


def facts(**changes: object) -> gate.Facts:
    base = gate.Facts(
        repository=REPOSITORY,
        pr_state="open",
        pr_draft=False,
        head_repository=REPOSITORY,
        base_repository=REPOSITORY,
        base_ref="main",
        base_sha=MAIN,
        head_sha=HEAD,
        main_head_sha=MAIN,
        compare_status="ahead",
        compare_merge_base_sha=MAIN,
        changed_files=TWO_FILES,
        changed_files_complete=True,
        units=(unit(),),
        statuses=(status(),),
        statuses_complete=True,
        changes_requested=False,
        reviews_complete=True,
        encoder_head_versioned=True,
        signing_encoder_version=VERSION,
        merge_queue_entries=0,
        prior_dispatches=0,
    )
    return dataclasses.replace(base, **changes)


@pytest.fixture
def opened(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both locks open: the switch on and one publisher enrolled."""

    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})


# --- The shipped state ------------------------------------------------------


def test_the_shipped_switch_is_off_and_nobody_is_enrolled() -> None:
    assert gate.AUTO_PROMOTION_ENABLED is False
    assert dict(gate.TRUSTED_REVIEW_PUBLISHERS) == {}


def test_switched_off_refuses_a_candidate_that_meets_every_rule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})
    decision = gate.decide(facts())
    assert decision == gate.Decision(False, ("automatic promotion is switched off",))


@pytest.mark.parametrize("value", [1, "true", "True", None, object()])
def test_only_exactly_true_turns_the_switch(
    monkeypatch: pytest.MonkeyPatch, value: object
) -> None:
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {PUBLISHER_ID: PUBLISHER})
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", value)
    assert gate.decide(facts()).dispatch is False


def test_switch_on_with_nobody_enrolled_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    decision = gate.decide(facts())
    assert decision.dispatch is False
    assert decision.reasons == (
        "no review status by an enrolled publisher on the candidate head",
    )


def test_only_the_review_status_module_imports_the_gate() -> None:
    """No workflow refers to the gate, and one module imports it.

    That module publishes nothing while nobody is enrolled
    (``tests/test_candidate_review_status.py``).
    """

    importers = []
    for folder in ("src", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            if path.name == "auto_promotion_gate.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                names: list[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""] + [a.name for a in node.names]
                if any("auto_promotion_gate" in name for name in names):
                    importers.append(str(path.relative_to(ROOT)))
    assert importers == ["src/axiom_encode/candidate_review_status.py"]
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert "auto_promotion" not in path.read_text(encoding="utf-8"), path.name


def test_the_unit_limit_is_within_the_limit_of_one_signing_run() -> None:
    assert 1 <= gate.MAX_AUTO_UNITS <= reviewed_pr_admission.MAX_PROMOTION_UNITS


# --- The good case, then one bad case for every rule ------------------------


def test_a_candidate_that_meets_every_rule_is_dispatched(opened: None) -> None:
    assert gate.decide(facts()) == gate.Decision(True, ())


def test_two_units_that_meet_every_rule_are_dispatched(opened: None) -> None:
    units = (second_unit(), unit())
    decision = gate.decide(
        facts(
            units=units,
            changed_files=FOUR_FILES,
            statuses=(status(description=description(*units)),),
        )
    )
    assert decision == gate.Decision(True, ())


def test_the_status_digest_covers_every_record_of_the_candidate(opened: None) -> None:
    """A status for the first unit's record alone does not cover two units."""

    decision = gate.decide(
        facts(units=(unit(), second_unit()), changed_files=FOUR_FILES)
    )
    assert decision.dispatch is False
    assert any("for other review records" in text for text in decision.reasons)


OTHER = "c" * 40
FORK = "contributor/rulespec-us"
INDEX = ".axiom/index/provisions_to_rules.json"


class Text(str):
    """A ``str`` subclass that answers every comparison with "equal"."""

    def __eq__(self, other: object) -> bool:
        return True

    def __ne__(self, other: object) -> bool:
        return False

    __hash__ = str.__hash__


def files(*entries: tuple[object, object]) -> tuple[gate.ChangedFile, ...]:
    return tuple(gate.ChangedFile(path, state) for path, state in entries)


BAD_FACTS = [
    # Pull request identity.
    ({"repository": "TheAxiomFoundation/axiom-encode"}, "not a RuleSpec repository"),
    ({"repository": "TheAxiomFoundation/rulespec-us-tn"}, "not a RuleSpec repository"),
    ({"repository": None}, "not a RuleSpec repository"),
    ({"pr_state": "closed"}, "is not open"),
    ({"pr_state": None}, "is not open"),
    ({"pr_state": Text("closed")}, "is not open"),
    ({"pr_draft": True}, "is a draft"),
    ({"pr_draft": None}, "is a draft"),
    ({"head_repository": FORK}, "not both in the RuleSpec repository"),
    ({"base_repository": FORK}, "not both in the RuleSpec repository"),
    (
        {"head_repository": FORK, "base_repository": FORK},
        "not both in the RuleSpec repository",
    ),
    ({"head_repository": None}, "not both in the RuleSpec repository"),
    ({"base_ref": "release"}, "base branch is not main"),
    # The current main head.
    ({"base_sha": OTHER}, "base is not the current main head"),
    ({"main_head_sha": OTHER}, "base is not the current main head"),
    ({"compare_status": "diverged"}, "does not contain the current main head"),
    ({"compare_status": "behind"}, "does not contain the current main head"),
    ({"compare_merge_base_sha": OTHER}, "does not contain the current main head"),
    ({"head_sha": MAIN}, "does not contain the current main head"),
    ({"head_sha": "b" * 39}, "was not read"),
    ({"head_sha": "b" * 41}, "was not read"),
    ({"head_sha": "B" * 40}, "was not read"),
    ({"main_head_sha": None}, "was not read"),
    # Units.
    ({"units": ()}, "does not hold 1 to"),
    ({"units": None}, "does not hold 1 to"),
    ({"units": "x"}, "does not hold 1 to"),
    ({"units": ({"module_path": MODULE},)}, "does not hold 1 to"),
    # Scope: only the module and its test file, both new.
    ({"changed_files_complete": False}, "changed files was not completely read"),
    ({"changed_files": None}, "changed files was not completely read"),
    ({"changed_files": ((MODULE, "added"),)}, "changed files was not completely read"),
    (
        {"changed_files": files((["a"], "added"), (COMPANION, "added"))},
        "changed files was not completely read",
    ),
    (
        {"changed_files": files((Text("x"), "added"), (COMPANION, "added"))},
        "changed files was not completely read",
    ),
    (
        {"changed_files": files((MODULE, "added"))},
        "not a unit's module or companion, or lacks one",
    ),
    (
        {
            "changed_files": TWO_FILES
            + files((".github/workflows/validate.yml", "modified"))
        },
        "not a unit's module or companion, or lacks one",
    ),
    (
        {"changed_files": TWO_FILES + files((INDEX, "modified"))},
        "not a unit's module or companion, or lacks one",
    ),
    (
        {"changed_files": files((MODULE, "added"), (MODULE, "added"))},
        "not a unit's module or companion, or lacks one",
    ),
    (
        {"changed_files": TWO_FILES + files((MODULE, "added"))},
        "not a unit's module or companion, or lacks one",
    ),
    (
        {"changed_files": files((MODULE, "modified"), (COMPANION, "added"))},
        "is not a new file",
    ),
    # The review status of an enrolled publisher.
    ({"statuses": ()}, "no review status by an enrolled publisher"),
    ({"statuses_complete": False}, "statuses of the candidate head were not"),
    ({"statuses": None}, "statuses of the candidate head were not"),
    ({"statuses": ({"state": "success"},)}, "statuses of the candidate head were not"),
    # Repository state.
    ({"changes_requested": True}, "changes-requested review is outstanding"),
    ({"changes_requested": None}, "changes-requested review is outstanding"),
    ({"reviews_complete": False}, "changes-requested review is outstanding"),
    ({"encoder_head_versioned": False}, "not covered by a version bump"),
    ({"encoder_head_versioned": None}, "not covered by a version bump"),
    ({"encoder_head_versioned": 1}, "not covered by a version bump"),
    ({"encoder_head_versioned": "true"}, "not covered by a version bump"),
    ({"merge_queue_entries": 1}, "merge queue is not empty"),
    ({"merge_queue_entries": None}, "merge queue was not read"),
    ({"merge_queue_entries": False}, "merge queue was not read"),
    ({"merge_queue_entries": -1}, "merge queue was not read"),
    ({"prior_dispatches": 1}, "already started for this head"),
    ({"prior_dispatches": None}, "earlier automatic signing runs"),
    ({"signing_encoder_version": None}, "signing encoder version was not read"),
    ({"signing_encoder_version": "0.2"}, "signing encoder version was not read"),
    ({"signing_encoder_version": VERSION + "x"}, "signing encoder version was not"),
    ({"signing_encoder_version": "0.02.2435"}, "signing encoder version was not"),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_FACTS)
def test_each_bad_fact_refuses(
    opened: None, changes: dict[str, object], reason: str
) -> None:
    decision = gate.decide(facts(**changes))
    assert decision.dispatch is False
    assert any(reason in text for text in decision.reasons), decision.reasons


def _edited(**changes: object) -> dict:
    edited = record()
    edited.update(changes)
    return edited


# A value that is callable is built when the test runs (it makes a record).
BAD_UNITS = [
    ({"rule_count": 0}, "has no executable rule"),
    ({"rule_count": None}, "rule count was not read"),
    ({"rule_count": True}, "rule count was not read"),
    ({"citation": None}, "citation was not read"),
    ({"citation": "us-ks/statute/79-32-999"}, "the record is for citation"),
    ({"module_sha256": None}, "file digests were not read"),
    ({"module_sha256": "9" * 64}, "the module changed after the review"),
    ({"companion_sha256": "2" * 63}, "file digests were not read"),
    ({"companion_sha256": "9" * 64}, "the companion test changed after the review"),
    # The review record.
    ({"record": None}, "review record is not plain JSON"),
    ({"record": "passed"}, "review record is not plain JSON"),
    ({"record": lambda: record(output=records.FAIL)}, "the review status is failed"),
    # A hand edit of the status alone contradicts the embedded review.
    ({"record": lambda: _edited(status="PASSED")}, "no admitting review record"),
    ({"record": lambda: _edited(extra=1)}, "no admitting review record"),
    (
        {"record": lambda: record(SECOND_CITATION, SECOND)},
        "the record is for citation",
    ),
    ({"record": lambda: record(version="0.2.1")}, "from an encoder version older"),
    ({"record": lambda: record(version="9.0.0")}, "newer than the signing encoder"),
    # The module path.
    (
        {"companion_path": "us-ks/statutes/other.test.yaml"},
        "not one module with its own companion",
    ),
    ({"companion_path": None}, "not one module with its own companion"),
    ({"module_path": COMPANION, "companion_path": COMPANION}, "not a RuleSpec module"),
    (
        {
            "module_path": "us-ks/statutes/x.test.yaml",
            "companion_path": "us-ks/statutes/x.test.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-ks/statutes/x.json",
            "companion_path": "us-ks/statutes/x.json.test.yaml",
        },
        "not a RuleSpec module",
    ),
    ({"module_path": None}, "not a RuleSpec module"),
    ({"module_path": Text(MODULE)}, "not a RuleSpec module"),
    ({"module_path": ".yaml", "companion_path": ".test.yaml"}, "not a RuleSpec module"),
    (
        {
            "module_path": ".github/workflows/evil.yaml",
            "companion_path": ".github/workflows/evil.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {"module_path": "us-ks/x.yaml", "companion_path": "us-ks/x.test.yaml"},
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-ks/scripts/a/x.yaml",
            "companion_path": "us-ks/scripts/a/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-ks/statutes/../x.yaml",
            "companion_path": "us-ks/statutes/../x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-ks/statutes/.hidden/x.yaml",
            "companion_path": "us-ks/statutes/.hidden/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "/us-ks/statutes/x.yaml",
            "companion_path": "/us-ks/statutes/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-kss/statutes/a/x.yaml",
            "companion_path": "us-kss/statutes/a/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-ks/statutes/a+b/x.yaml",
            "companion_path": "us-ks/statutes/a+b/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    (
        {
            "module_path": "us-ks/statutes/" + "a" * 256 + "/x.yaml",
            "companion_path": "us-ks/statutes/" + "a" * 256 + "/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
    ({"module_sha256": "1" * 65}, "file digests were not read"),
    # Another country's tree in this repository.
    (
        {
            "module_path": "uk/statutes/a/x.yaml",
            "companion_path": "uk/statutes/a/x.test.yaml",
        },
        "not a RuleSpec module",
    ),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_UNITS)
def test_each_bad_unit_refuses(
    opened: None, changes: dict[str, object], reason: str
) -> None:
    built = {
        name: value() if callable(value) else value for name, value in changes.items()
    }
    bad = unit(**built)
    paths = files((bad.module_path, "added"), (bad.companion_path, "added"))
    decision = gate.decide(facts(units=(bad,), changed_files=paths))
    assert decision.dispatch is False
    assert any(reason in text for text in decision.reasons), decision.reasons


def test_a_bad_unit_never_raises(opened: None) -> None:
    class Loud:
        def __format__(self, spec: str) -> str:
            raise RuntimeError("formatted")

        def __str__(self) -> str:
            raise RuntimeError("printed")

    decision = gate.decide(facts(units=(unit(module_path=Loud()),)))
    assert decision.dispatch is False


BAD_STATUSES = [
    # Forged: an account with write access that is not enrolled.
    ({"creator_id": 7}, "no review status by an enrolled publisher"),
    ({"creator_id": True}, "not completely read"),
    ({"creator_id": str(PUBLISHER_ID)}, "not completely read"),
    # A recycled login under another id, and the enrolled id under another login.
    ({"creator_login": "someone-else"}, "no review status by an enrolled publisher"),
    ({"creator_type": "Bot"}, "no review status by an enrolled publisher"),
    ({"context": "axiom/other"}, "no review status by an enrolled publisher"),
    ({"state": "failure"}, "trusted review status is not success"),
    ({"state": "pending"}, "trusted review status is not success"),
    ({"state": "error"}, "trusted review status is not success"),
    ({"state": Text("failure")}, "not completely read"),
    # Replayed: a passed status for other records.
    (
        {"description": gate.REVIEW_DESCRIPTION_PREFIX + "9" * 64},
        "for other review records",
    ),
    ({"description": "9" * 64}, "for other review records"),
    ({"description": None}, "for other review records"),
]


@pytest.mark.parametrize(
    "malformed",
    [
        {"context": None},
        {"state": None},
        {"description": 7},
        {"creator_id": str(PUBLISHER_ID)},
        {"creator_id": True},
        {"creator_login": None},
        {"creator_type": None},
        {"creator_id": None},
    ],
)
def test_a_malformed_earlier_status_beside_a_good_one_refuses(
    opened: None, malformed: dict
) -> None:
    """A trusted failure with one field of another type is not skipped."""

    earlier = status(**({"state": "failure"} | malformed))
    decision = gate.decide(facts(statuses=(earlier, status())))
    assert decision.dispatch is False
    assert decision.reasons == (
        "the commit statuses of the candidate head were not completely read",
    )


def test_a_status_of_a_deleted_account_is_read_and_has_no_weight(
    opened: None,
) -> None:
    gone = status(creator_id=None, creator_login=None, creator_type=None)
    assert gate.decide(facts(statuses=(gone, status()))) == gate.Decision(True, ())


@pytest.mark.parametrize(("changes", "reason"), BAD_STATUSES)
def test_each_bad_review_status_refuses(
    opened: None, changes: dict[str, object], reason: str
) -> None:
    decision = gate.decide(facts(statuses=(status(**changes),)))
    assert decision.dispatch is False
    assert any(reason in text for text in decision.reasons), decision.reasons


class Boom:
    def __getattribute__(self, name: str) -> object:
        raise RuntimeError(name)


class RaisingItems(dict):
    def items(self):  # type: ignore[override]
        raise RuntimeError("items")


class RaisingIter(dict):
    def __iter__(self):  # type: ignore[override]
        raise RuntimeError("iter")


class RaisingGet(dict):
    def __getitem__(self, key: object) -> object:
        raise RuntimeError("getitem")


def _nested(kind: type, key: str) -> dict:
    hostile = record()
    value = hostile[key]
    hostile[key] = [kind(value[0])] if isinstance(value, list) else kind(value)
    return hostile


HOSTILE_RECORDS = [
    Boom,
    lambda: RaisingItems(record()),
    lambda: RaisingIter(record()),
    lambda: RaisingGet(record()),
    lambda: _nested(RaisingItems, "findings"),
    lambda: _nested(RaisingItems, "generalist_review"),
    lambda: _nested(RaisingGet, "generalist_review"),
    lambda: {**record(), "created_at": float("nan")},
    lambda: {**record(), "run": {1, 2}},
    lambda: [record()],
]


@pytest.mark.parametrize("build", HOSTILE_RECORDS)
def test_a_hostile_record_never_raises_and_only_its_plain_copy_counts(
    opened: None, build: object
) -> None:
    """Refused, unless its plain JSON copy is exactly the good record."""

    decision = gate.decide(facts(units=(unit(record=build()),)))  # type: ignore[operator]
    if decision.dispatch:
        assert gate._plain_record(build()) == record()  # type: ignore[operator]
    else:
        assert any("review record" in text for text in decision.reasons)


def test_hostile_records_include_refused_ones(opened: None) -> None:
    refused = [
        build
        for build in HOSTILE_RECORDS
        if not gate.decide(facts(units=(unit(record=build()),))).dispatch
    ]
    assert len(refused) >= 5


def _shaped(key: str, field: str, value: object) -> dict:
    shaped = record()
    shaped[key][0][field] = value
    return shaped


@pytest.mark.parametrize(
    "build",
    [
        lambda: _shaped("findings", "severity", []),
        lambda: _shaped("calls", "status", {}),
    ],
)
def test_a_plain_record_of_an_unhashable_word_refuses(
    opened: None, build: object
) -> None:
    """Valid JSON of a shape on which the record reader used to raise."""

    decision = gate.decide(facts(units=(unit(record=build()),)))  # type: ignore[operator]
    assert decision.dispatch is False
    assert any(
        text.startswith(f"{MODULE}: no admitting review record")
        for text in decision.reasons
    )


def test_a_record_reader_that_raises_refuses(
    opened: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_args: object, **_kwargs: object) -> list[str]:
        raise TypeError("unhashable type: 'list'")

    monkeypatch.setattr(candidate_review_record, "unit_record_issues", fail)
    decision = gate.decide(facts())
    assert decision.dispatch is False
    assert f"{MODULE}: the review record was not judged" in decision.reasons


def test_a_digest_that_cannot_be_computed_refuses(
    opened: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_records: object) -> str:
        raise RecursionError

    good = facts()
    monkeypatch.setattr(gate, "records_digest", fail)
    decision = gate.decide(good)
    assert decision.dispatch is False
    assert "the digest of the review records was not computed" in decision.reasons


def test_the_digest_covers_the_plain_copy_not_the_object(opened: None) -> None:
    class Dup(dict):
        def items(self):  # type: ignore[override]
            # Sorts before the real entry, so the real one is read last.
            first = [("citation", "us-ks/statute/79-32-000")]
            return first + list(dict.items(self))

    odd = Dup(record())
    assert gate._plain_record(odd) == record()
    assert gate.decide(facts(units=(unit(record=odd),))) == gate.Decision(True, ())


def test_the_digest_orders_records_by_module_path(opened: None) -> None:
    """Not by record content: here the two orders are opposite."""

    def make(citation: str, name: str) -> gate.Unit:
        path = f"us-ks/statutes/{name}.yaml"
        return unit(
            citation=citation,
            module_path=path,
            companion_path=f"us-ks/statutes/{name}.test.yaml",
            record=record(citation, path),
        )

    low, high = make("us-ks/statute/zz", "aa"), make("us-ks/statute/aa", "zz")
    texts = [records.crr.canonical_json(item.record) for item in (low, high)]
    assert texts[0] > texts[1]
    expected = gate.REVIEW_DESCRIPTION_PREFIX + gate.records_digest(
        [low.record, high.record]
    )
    changed = files(
        *(
            (path, "added")
            for item in (low, high)
            for path in (item.module_path, item.companion_path)
        )
    )
    for units in ((low, high), (high, low)):
        decision = gate.decide(
            facts(
                units=units,
                changed_files=changed,
                statuses=(status(description=expected),),
            )
        )
        assert decision == gate.Decision(True, ())


@pytest.mark.parametrize("field", ["citation", "rulespec_path"])
def test_a_record_field_that_claims_equality_is_judged_by_its_text(
    opened: None, field: str
) -> None:
    """The judged record is the plain JSON copy that the digest covers."""

    forged = record()
    forged[field] = Text(
        "us-ks/statute/79-32-999"
        if field == "citation"
        else "us-ks/statutes/79-32-999.yaml"
    )
    bad = unit(record=forged)
    decision = gate.decide(
        facts(units=(bad,), statuses=(status(description=description(bad)),))
    )
    assert decision.dispatch is False
    assert any("no admitting review record" in text for text in decision.reasons)


def _text_fields(item: object) -> list[str]:
    return [
        field.name
        for field in dataclasses.fields(item)  # type: ignore[arg-type]
        if type(getattr(item, field.name)) is str
    ]


def test_every_text_fact_refuses_a_str_subclass(opened: None) -> None:
    """No text fact is compared through an object's own ``__eq__``."""

    good = facts()
    for name in _text_fields(good):
        changed = facts(**{name: Text(getattr(good, name))})
        assert gate.decide(changed).dispatch is False, name
    for name in _text_fields(status()):
        changed_status = status(**{name: Text(getattr(status(), name))})
        assert gate.decide(facts(statuses=(changed_status,))).dispatch is False, name
    for name in _text_fields(unit()):
        changed_unit = unit(**{name: Text(getattr(unit(), name))})
        assert gate.decide(facts(units=(changed_unit,))).dispatch is False, name
    for index in (0, 1):
        for name in ("path", "status"):
            entries = list(TWO_FILES)
            entries[index] = dataclasses.replace(
                entries[index], **{name: Text(getattr(entries[index], name))}
            )
            changed = facts(changed_files=tuple(entries))
            assert gate.decide(changed).dispatch is False, (index, name)


@pytest.mark.parametrize(
    "flag", ["changed_files_complete", "statuses_complete", "reviews_complete"]
)
@pytest.mark.parametrize("value", [None, 1, "true", False])
def test_a_completeness_flag_must_be_exactly_true(
    opened: None, flag: str, value: object
) -> None:
    assert gate.decide(facts(**{flag: value})).dispatch is False


def test_subclasses_of_the_fact_types_refuse(opened: None) -> None:
    class MyFacts(gate.Facts):
        pass

    class MyUnit(gate.Unit):
        pass

    class MyFile(gate.ChangedFile):
        pass

    class MyStatus(gate.CommitStatus):
        pass

    class MyTuple(tuple):
        pass

    good = facts()
    values = {
        field.name: getattr(good, field.name) for field in dataclasses.fields(good)
    }
    assert gate.decide(MyFacts(**values)).dispatch is False
    one = unit()
    fields = {f.name: getattr(one, f.name) for f in dataclasses.fields(one)}
    assert gate.decide(facts(units=(MyUnit(**fields),))).dispatch is False
    assert gate.decide(facts(units=MyTuple((one,)))).dispatch is False
    assert gate.decide(facts(changed_files=MyTuple(TWO_FILES))).dispatch is False
    odd_file = (MyFile(MODULE, "added"), TWO_FILES[1])
    assert gate.decide(facts(changed_files=odd_file)).dispatch is False
    seen = status()
    odd = MyStatus(**{f.name: getattr(seen, f.name) for f in dataclasses.fields(seen)})
    assert gate.decide(facts(statuses=(odd,))).dispatch is False
    assert gate.decide(facts(statuses=MyTuple((seen,)))).dispatch is False


class _EqualToEveryType(type):
    """A metaclass whose classes compare equal to ``list`` and ``tuple``."""

    def __eq__(cls, other: object) -> bool:
        return True

    __hash__ = type.__hash__


@pytest.mark.parametrize("field", ["units", "changed_files", "statuses"])
def test_a_collection_whose_type_claims_to_be_a_tuple_refuses(
    opened: None, field: str
) -> None:
    """``type(x) in (list, tuple)`` would let it through; identity does not."""

    class Shifty(tuple, metaclass=_EqualToEveryType):
        pass

    good = facts()
    assert type(Shifty()) in (list, tuple)
    odd = Shifty(getattr(good, field))
    assert gate.decide(dataclasses.replace(good, **{field: odd})).dispatch is False


def test_true_is_not_the_enrolled_identity_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gate, "AUTO_PROMOTION_ENABLED", True)
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {1: PUBLISHER})
    assert gate.decide(facts(statuses=(status(creator_id=1),))).dispatch is True
    assert gate.decide(facts(statuses=(status(creator_id=True),))).dispatch is False


def test_a_status_for_a_record_that_was_edited_afterwards_refuses(
    opened: None,
) -> None:
    """The digest is taken from the record that is judged, not passed in."""

    other = record()
    other["created_at"] = "2026-11-25T21:30:01Z"
    decision = gate.decide(facts(units=(unit(record=other),)))
    assert decision.dispatch is False
    assert any("for other review records" in text for text in decision.reasons)


def test_a_status_by_an_account_that_is_not_enrolled_has_no_weight(
    opened: None,
) -> None:
    """Neither a forged pass nor a forged failure changes the decision."""

    forged_failure = status(creator_id=7, creator_login="contributor", state="failure")
    forged_pass = status(creator_id=7, creator_login="contributor")
    assert gate.decide(facts(statuses=(forged_failure, status()))).dispatch is True
    assert gate.decide(facts(statuses=(forged_pass,))).dispatch is False


@pytest.mark.parametrize("first", ["failure", "success", "pending"])
def test_a_second_trusted_review_of_one_head_refuses(opened: None, first: str) -> None:
    """One attempt: a failed review cannot be followed by a passed one."""

    decision = gate.decide(facts(statuses=(status(state=first), status())))
    assert decision.dispatch is False
    assert decision.reasons == (
        "more than one review status by an enrolled publisher on this head",
    )


def test_too_many_units_refuse(opened: None) -> None:
    units = tuple(
        unit(
            module_path=f"us-ks/statutes/{index}.yaml",
            companion_path=f"us-ks/statutes/{index}.test.yaml",
        )
        for index in range(gate.MAX_AUTO_UNITS + 1)
    )
    decision = gate.decide(facts(units=units))
    assert decision.dispatch is False
    assert any("does not hold 1 to" in text for text in decision.reasons)


def test_two_units_with_one_file_refuse(opened: None) -> None:
    decision = gate.decide(facts(units=(unit(), unit())))
    assert decision.dispatch is False
    assert "two units name the same file" in decision.reasons


@pytest.mark.parametrize("citation", [CITATION, CITATION.replace("statute", "Statute")])
def test_two_units_of_one_citation_refuse(opened: None, citation: str) -> None:
    """The signing selector takes one unit per citation."""

    units = (
        unit(),
        unit(
            citation=citation,
            module_path=SECOND,
            companion_path=SECOND_TEST,
            record=record(citation, SECOND),
        ),
    )
    decision = gate.decide(
        facts(
            units=units,
            changed_files=FOUR_FILES,
            statuses=(status(description=description(*units)),),
        )
    )
    assert decision == gate.Decision(False, ("two units name the same citation",))


def test_one_bad_unit_of_two_refuses_all(opened: None) -> None:
    units = (unit(), second_unit(rule_count=0))
    decision = gate.decide(
        facts(
            units=units,
            changed_files=FOUR_FILES,
            statuses=(status(description=description(*units)),),
        )
    )
    assert decision.dispatch is False
    assert decision.reasons == (f"{SECOND}: the module has no executable rule",)


def test_independent_reasons_are_reported_together(opened: None) -> None:
    decision = gate.decide(
        facts(pr_draft=True, merge_queue_entries=2, encoder_head_versioned=False)
    )
    assert decision.dispatch is False
    assert len(decision.reasons) == 3


def test_facts_of_the_wrong_type_refuse(opened: None) -> None:
    assert gate.decide({"pr_state": "open"}).dispatch is False  # type: ignore[arg-type]


def test_every_fact_has_a_bad_case() -> None:
    """A new fact without a known-bad case fails here."""

    covered = {name for changes, _ in BAD_FACTS for name in changes}
    assert covered == {field.name for field in dataclasses.fields(gate.Facts)}
    covered_unit = {name for changes, _ in BAD_UNITS for name in changes}
    assert covered_unit == {field.name for field in dataclasses.fields(gate.Unit)}
    covered_status = {name for changes, _ in BAD_STATUSES for name in changes}
    assert covered_status == {
        field.name for field in dataclasses.fields(gate.CommitStatus)
    }


# --- Review round 4: the citation, letter case, hollow facts ------------------


@pytest.mark.parametrize(
    "citation",
    [
        "uk/statute/x",  # another country
        "usa/statute/x",  # the country is a prefix of another word
        "us-ks/statute/a+b@c",  # characters the signing selector refuses
        "us-ks/statute/../x",
        "us-ks//x",
        "us-ks/statute/x/",
        "us-ks/statute/" + "a" * 512,
    ],
)
def test_a_citation_that_the_signing_selector_refuses_is_refused(
    opened: None, citation: str
) -> None:
    """Everything else agrees: the record and the status are for this citation."""

    try:
        named = unit(citation=citation, record=record(citation, MODULE))
    except Exception:  # noqa: BLE001 - the record builder may refuse it first
        named = unit(citation=citation)
    decision = gate.decide(
        facts(units=(named,), statuses=(status(description=description(named)),))
    )
    assert decision.dispatch is False
    assert any("citation was not read" in reason for reason in decision.reasons)


def test_the_gate_takes_every_citation_form_of_the_signing_selector() -> None:
    from axiom_encode import reviewed_pr_admission as admission

    for citation in (CITATION, "us/statute/26/21", "us-ks/regulation/a.b_c-d"):
        assert gate._is_citation(citation, "us")
        admission.PromotionSelector(
            country="us",
            pr=1,
            head="a" * 40,
            citation=citation,
            rulespec_path=MODULE,
            branch="b",
            actor="a",
            run_id="1",
        )


def test_two_units_that_differ_only_by_letter_case_refuse(opened: None) -> None:
    upper = "us-ks/statutes/79-32-296A.yaml"
    lower = "us-ks/statutes/79-32-296a.yaml"
    first = unit(
        module_path=upper,
        companion_path=upper[:-5] + ".test.yaml",
        record=record(CITATION, upper),
    )
    second = unit(
        citation=SECOND_CITATION,
        module_path=lower,
        companion_path=lower[:-5] + ".test.yaml",
        record=record(SECOND_CITATION, lower),
    )
    decision = gate.decide(
        facts(
            units=(first, second),
            changed_files=files(
                *(
                    (path, "added")
                    for item in (first, second)
                    for path in (item.module_path, item.companion_path)
                )
            ),
            statuses=(status(description=description(first, second)),),
        )
    )
    assert decision.dispatch is False
    assert decision.reasons == ("two units name the same file",) or (
        "two units name the same file" in decision.reasons
    )


def test_a_module_path_over_the_length_limit_refuses(opened: None) -> None:
    long = "us-ks/statutes/" + "/".join(["a" * 100] * 5) + ".yaml"
    assert len(long) > 512
    named = unit(module_path=long, companion_path=long[:-5] + ".test.yaml")
    decision = gate.decide(
        facts(
            units=(named,),
            changed_files=files((long, "added"), (long[:-5] + ".test.yaml", "added")),
        )
    )
    assert decision.dispatch is False
    assert any("not a RuleSpec module path" in reason for reason in decision.reasons)


@pytest.mark.parametrize(
    "kind", [gate.Facts, gate.Unit, gate.CommitStatus, gate.ChangedFile]
)
def test_a_fact_object_without_its_fields_refuses_and_does_not_raise(
    opened: None, kind: type
) -> None:
    hollow = object.__new__(kind)
    if kind is gate.Facts:
        built = hollow
    elif kind is gate.Unit:
        built = facts(units=(hollow,))
    elif kind is gate.CommitStatus:
        built = facts(statuses=(hollow,))
    else:
        built = facts(changed_files=(hollow, hollow))
    decision = gate.decide(built)
    assert decision.dispatch is False
    assert decision.reasons


def test_the_version_floor_is_a_version() -> None:
    assert gate._version(gate.REVIEW_MIN_ENCODER_VERSION) is not None


# --- An enrolled GitHub App ----------------------------------------------------

APP_ID = 990001
APP_LOGIN = "axiom-candidate-review[bot]"


def app_status(**changes: object) -> gate.CommitStatus:
    identity: dict[str, object] = {
        "creator_id": APP_ID,
        "creator_login": APP_LOGIN,
        "creator_type": "Bot",
    }
    return status(**(identity | changes))


def test_an_enrolled_app_admits_its_own_status(
    opened: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        gate, "TRUSTED_REVIEW_PUBLISHERS", {APP_ID: gate.AppPublisher(APP_LOGIN)}
    )
    assert gate.decide(facts(statuses=(app_status(),))) == gate.Decision(True, ())


NOT_THE_APP = [
    pytest.param(
        {"creator_id": 990002, "creator_login": "other-app[bot]"}, id="another-app"
    ),
    pytest.param({"creator_id": 990002}, id="same-login-other-id"),
    pytest.param({"creator_login": "other-app[bot]"}, id="same-id-other-login"),
    pytest.param({"creator_login": "Axiom-Candidate-Review[bot]"}, id="letter-case"),
    pytest.param({"creator_type": None}, id="type-missing"),
    pytest.param({"creator_type": "User"}, id="type-user"),
    pytest.param({"creator_type": "bot"}, id="type-letter-case"),
    pytest.param({"creator_type": "Mannequin"}, id="type-other"),
    pytest.param(
        {"creator_login": "axiom-candidate-review", "creator_type": "User"},
        id="person-with-the-same-id-and-a-look-alike-login",
    ),
    pytest.param(
        {
            "creator_id": 990003,
            "creator_login": "axiom-candidate-review",
            "creator_type": "User",
        },
        id="person-with-a-look-alike-login",
    ),
    pytest.param(
        {"creator_id": 41898282, "creator_login": "github-actions[bot]"},
        id="github-actions",
    ),
    pytest.param(
        {"creator_id": None, "creator_login": None, "creator_type": None},
        id="deleted-account",
    ),
    pytest.param({"creator_id": str(APP_ID)}, id="id-as-text"),
]


@pytest.mark.parametrize("changes", NOT_THE_APP)
def test_no_other_account_stands_for_the_enrolled_app(
    opened: None, monkeypatch: pytest.MonkeyPatch, changes: dict
) -> None:
    monkeypatch.setattr(
        gate, "TRUSTED_REVIEW_PUBLISHERS", {APP_ID: gate.AppPublisher(APP_LOGIN)}
    )
    other = app_status(**changes)
    assert gate._enrolled_publisher(other) is False
    assert gate.decide(facts(statuses=(other,))).dispatch is False


@pytest.mark.parametrize("login", [PUBLISHER, APP_LOGIN])
def test_a_persons_entry_never_matches_a_bot(
    monkeypatch: pytest.MonkeyPatch, login: str
) -> None:
    """Also when the entry holds a bot's login: an App needs its own form."""

    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {APP_ID: login})
    assert gate._enrolled_publisher(app_status(creator_login=login)) is False


class _LikeApp(gate.AppPublisher):
    pass


@pytest.mark.parametrize(
    ("identity", "entry"),
    [
        # The token of every workflow on every branch.
        (41898282, gate.AppPublisher("github-actions[bot]")),
        (41898282, gate.AppPublisher(APP_LOGIN)),
        (APP_ID, gate.AppPublisher("github-actions[bot]")),
        # Not the login of an App's bot account.
        (APP_ID, gate.AppPublisher("axiom-candidate-review")),
        (APP_ID, gate.AppPublisher("[bot]")),
        (APP_ID, gate.AppPublisher(None)),  # type: ignore[arg-type]
        # Not one of the two forms.
        (APP_ID, _LikeApp(APP_LOGIN)),
        (APP_ID, (APP_LOGIN, "Bot")),
        (APP_ID, {"login": APP_LOGIN}),
        (APP_ID, None),
    ],
)
def test_an_entry_that_cannot_be_an_app_admits_nobody(
    monkeypatch: pytest.MonkeyPatch, identity: int, entry: object
) -> None:
    monkeypatch.setattr(gate, "TRUSTED_REVIEW_PUBLISHERS", {identity: entry})
    login = getattr(entry, "login", APP_LOGIN)
    for account_type in ("Bot", "User"):
        assert (
            gate._enrolled_publisher(
                app_status(
                    creator_id=identity,
                    creator_login=login,
                    creator_type=account_type,
                )
            )
            is False
        )
