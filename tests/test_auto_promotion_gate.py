"""The automatic promotion gate: switched off, and every rule has a bad case."""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from axiom_encode import auto_promotion_gate as gate
from axiom_encode import reviewed_pr_admission

ROOT = Path(__file__).resolve().parents[1]
PUBLISHER_ID = 4242
PUBLISHER = "review-publisher"
REPOSITORY = "TheAxiomFoundation/rulespec-us"
MAIN = "a" * 40
HEAD = "b" * 40
MODULE = "us-ks/statutes/79-32-296.yaml"
COMPANION = "us-ks/statutes/79-32-296.test.yaml"
MODULE_SHA = "1" * 64
COMPANION_SHA = "2" * 64
RECORDS_SHA = "3" * 64


def unit(**changes: object) -> gate.Unit:
    base = gate.Unit(
        module_path=MODULE,
        companion_path=COMPANION,
        module_sha256=MODULE_SHA,
        companion_sha256=COMPANION_SHA,
        rule_count=3,
        record_status="passed",
        record_module_sha256=MODULE_SHA,
        record_companion_sha256=COMPANION_SHA,
        record_encoder_version=gate.REVIEW_MIN_ENCODER_VERSION,
    )
    return dataclasses.replace(base, **changes)


def status(**changes: object) -> gate.CommitStatus:
    base = gate.CommitStatus(
        context=gate.REVIEW_STATUS_CONTEXT,
        state="success",
        description=gate.REVIEW_DESCRIPTION_PREFIX + RECORDS_SHA,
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
        changed_files=(
            gate.ChangedFile(MODULE, "added"),
            gate.ChangedFile(COMPANION, "added"),
        ),
        changed_files_complete=True,
        units=(unit(),),
        records_sha256=RECORDS_SHA,
        statuses=(status(),),
        statuses_complete=True,
        changes_requested=False,
        reviews_complete=True,
        encoder_head_versioned=True,
        signing_encoder_version=gate.REVIEW_MIN_ENCODER_VERSION,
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


def test_no_code_imports_the_gate() -> None:
    """Inert: no module, script or workflow refers to the gate."""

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
    assert importers == []
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        assert "auto_promotion" not in path.read_text(encoding="utf-8"), path.name


def test_the_unit_limit_is_within_the_limit_of_one_signing_run() -> None:
    assert 1 <= gate.MAX_AUTO_UNITS <= reviewed_pr_admission.MAX_PROMOTION_UNITS


# --- The good case, then one bad case for every rule ------------------------


def test_a_candidate_that_meets_every_rule_is_dispatched(opened: None) -> None:
    assert gate.decide(facts()) == gate.Decision(True, ())


def test_two_units_that_meet_every_rule_are_dispatched(opened: None) -> None:
    second = "us-ks/statutes/79-32-297.yaml"
    second_test = "us-ks/statutes/79-32-297.test.yaml"
    decision = gate.decide(
        facts(
            units=(unit(), unit(module_path=second, companion_path=second_test)),
            changed_files=(
                gate.ChangedFile(MODULE, "added"),
                gate.ChangedFile(COMPANION, "added"),
                gate.ChangedFile(second, "added"),
                gate.ChangedFile(second_test, "added"),
            ),
        )
    )
    assert decision == gate.Decision(True, ())


OTHER = "c" * 40
FORK = "contributor/rulespec-us"

BAD_FACTS = [
    # Pull request identity.
    ({"repository": "TheAxiomFoundation/axiom-encode"}, "not a RuleSpec repository"),
    ({"repository": None}, "not a RuleSpec repository"),
    ({"pr_state": "closed"}, "is not open"),
    ({"pr_draft": True}, "is a draft"),
    ({"pr_draft": None}, "is a draft"),
    ({"head_repository": FORK}, "not both in the RuleSpec repository"),
    ({"base_repository": FORK}, "not both in the RuleSpec repository"),
    ({"head_repository": None}, "not both in the RuleSpec repository"),
    ({"base_ref": "release"}, "base branch is not main"),
    # The current main head.
    ({"base_sha": OTHER}, "base is not the current main head"),
    ({"main_head_sha": OTHER}, "base is not the current main head"),
    ({"compare_status": "diverged"}, "does not contain the current main head"),
    ({"compare_status": "behind"}, "does not contain the current main head"),
    ({"compare_merge_base_sha": OTHER}, "does not contain the current main head"),
    ({"head_sha": "b" * 39}, "was not read"),
    ({"main_head_sha": None}, "was not read"),
    # Units.
    ({"units": ()}, "does not hold 1 to"),
    ({"units": None}, "does not hold 1 to"),
    ({"units": ({"module_path": MODULE},)}, "does not hold 1 to"),
    # Scope: only the module and its test file, both new.
    ({"changed_files_complete": False}, "changed files was not completely read"),
    ({"changed_files": None}, "changed files was not completely read"),
    ({"changed_files": ((MODULE, "added"),)}, "changed files was not completely read"),
    (
        {"changed_files": (gate.ChangedFile(MODULE, "added"),)},
        "not a unit's module or companion, or lacks one",
    ),
    (
        {
            "changed_files": (
                gate.ChangedFile(MODULE, "added"),
                gate.ChangedFile(COMPANION, "added"),
                gate.ChangedFile(".github/workflows/validate.yml", "modified"),
            )
        },
        "not a unit's module or companion, or lacks one",
    ),
    (
        {
            "changed_files": (
                gate.ChangedFile(MODULE, "added"),
                gate.ChangedFile(COMPANION, "added"),
                gate.ChangedFile(".axiom/index/provisions_to_rules.json", "modified"),
            )
        },
        "not a unit's module or companion, or lacks one",
    ),
    (
        {
            "changed_files": (
                gate.ChangedFile(MODULE, "added"),
                gate.ChangedFile(MODULE, "added"),
            )
        },
        "not a unit's module or companion, or lacks one",
    ),
    (
        {
            "changed_files": (
                gate.ChangedFile(MODULE, "modified"),
                gate.ChangedFile(COMPANION, "added"),
            )
        },
        "is not a new file",
    ),
    # The review status of an enrolled publisher.
    ({"statuses": ()}, "no review status by an enrolled publisher"),
    ({"statuses_complete": False}, "statuses of the candidate head were not"),
    ({"statuses": None}, "statuses of the candidate head were not"),
    ({"statuses": ({"state": "success"},)}, "statuses of the candidate head were not"),
    ({"records_sha256": None}, "digest of the review records was not computed"),
    # Repository state.
    ({"changes_requested": True}, "changes-requested review is outstanding"),
    ({"changes_requested": None}, "changes-requested review is outstanding"),
    ({"reviews_complete": False}, "changes-requested review is outstanding"),
    ({"encoder_head_versioned": False}, "not covered by a version bump"),
    ({"encoder_head_versioned": None}, "not covered by a version bump"),
    ({"merge_queue_entries": 1}, "merge queue is not empty"),
    ({"merge_queue_entries": None}, "merge queue was not read"),
    ({"merge_queue_entries": False}, "merge queue was not read"),
    ({"merge_queue_entries": -1}, "merge queue was not read"),
    ({"prior_dispatches": 1}, "already started for this head"),
    ({"prior_dispatches": None}, "earlier automatic signing runs"),
    ({"signing_encoder_version": None}, "signing encoder version was not read"),
    ({"signing_encoder_version": "0.2"}, "signing encoder version was not read"),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_FACTS)
def test_each_bad_fact_refuses(
    opened: None, changes: dict[str, object], reason: str
) -> None:
    decision = gate.decide(facts(**changes))
    assert decision.dispatch is False
    assert any(reason in text for text in decision.reasons), decision.reasons


BAD_UNITS = [
    ({"rule_count": 0}, "has no executable rule"),
    ({"rule_count": None}, "rule count was not read"),
    ({"rule_count": True}, "rule count was not read"),
    ({"module_sha256": None}, "file digests were not read"),
    ({"companion_sha256": "2" * 63}, "file digests were not read"),
    ({"record_status": "failed"}, "no review record with the status passed"),
    ({"record_status": "error"}, "no review record with the status passed"),
    ({"record_status": None}, "no review record with the status passed"),
    ({"record_status": "PASSED"}, "no review record with the status passed"),
    ({"record_module_sha256": "9" * 64}, "review record is for other bytes"),
    ({"record_companion_sha256": "9" * 64}, "review record is for other bytes"),
    ({"record_encoder_version": None}, "names no encoder version"),
    ({"record_encoder_version": "0.2.1"}, "from an encoder version outside"),
    ({"record_encoder_version": "9.0.0"}, "from an encoder version outside"),
    (
        {"companion_path": "us-ks/statutes/other.test.yaml"},
        "not one module with its own companion",
    ),
    (
        {"module_path": COMPANION, "companion_path": COMPANION},
        "not one module with its own companion",
    ),
    ({"module_path": "us-ks/statutes/x.json"}, "not one module with its own companion"),
    ({"module_path": None}, "not one module with its own companion"),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_UNITS)
def test_each_bad_unit_refuses(
    opened: None, changes: dict[str, object], reason: str
) -> None:
    decision = gate.decide(facts(units=(unit(**changes),)))
    assert decision.dispatch is False
    assert any(reason in text for text in decision.reasons), decision.reasons


BAD_STATUSES = [
    # Forged: an account with write access that is not enrolled.
    ({"creator_id": 7}, "no review status by an enrolled publisher"),
    ({"creator_id": True}, "no review status by an enrolled publisher"),
    ({"creator_id": str(PUBLISHER_ID)}, "no review status by an enrolled publisher"),
    # A recycled login under another id, and the enrolled id under another login.
    ({"creator_login": "someone-else"}, "no review status by an enrolled publisher"),
    ({"creator_type": "Bot"}, "no review status by an enrolled publisher"),
    ({"context": "axiom/other"}, "no review status by an enrolled publisher"),
    ({"state": "failure"}, "trusted review status is not success"),
    ({"state": "pending"}, "trusted review status is not success"),
    ({"state": "error"}, "trusted review status is not success"),
    # Replayed: a passed status for other records.
    (
        {"description": gate.REVIEW_DESCRIPTION_PREFIX + "9" * 64},
        "for other review records",
    ),
    ({"description": RECORDS_SHA}, "for other review records"),
    ({"description": None}, "for other review records"),
]


@pytest.mark.parametrize(("changes", "reason"), BAD_STATUSES)
def test_each_bad_review_status_refuses(
    opened: None, changes: dict[str, object], reason: str
) -> None:
    decision = gate.decide(facts(statuses=(status(**changes),)))
    assert decision.dispatch is False
    assert any(reason in text for text in decision.reasons), decision.reasons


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


def test_one_bad_unit_of_two_refuses_all(opened: None) -> None:
    second = "us-ks/statutes/79-32-297.yaml"
    second_test = "us-ks/statutes/79-32-297.test.yaml"
    decision = gate.decide(
        facts(
            units=(
                unit(),
                unit(module_path=second, companion_path=second_test, rule_count=0),
            ),
            changed_files=(
                gate.ChangedFile(MODULE, "added"),
                gate.ChangedFile(COMPANION, "added"),
                gate.ChangedFile(second, "added"),
                gate.ChangedFile(second_test, "added"),
            ),
        )
    )
    assert decision.dispatch is False
    assert decision.reasons == (f"{second}: the module has no executable rule",)


def test_every_reason_is_reported_at_once(opened: None) -> None:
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
