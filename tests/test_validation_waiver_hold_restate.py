"""A move of the held encoder-main verifier may restate exactly what it proves."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
from argparse import Namespace
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode import validation_waiver_hold_restate as hold
from axiom_encode.validation_waiver_restate import (
    RestateRefused,
    fingerprint_canonical_outcome,
)
from axiom_encode.validation_waivers import canonicalize_outcome, fingerprint_outcome

OLD, NEW = "1" * 40, "2" * 40
MODULE = "us-az/policies/care.yaml"
SECOND = "us-az/policies/other.yaml"
KNOWN = "Proof source evidence not found: rule `a`."
FOUND = "Federal slot fill mismatch: rule `a`."
_EXPIRES = (date.today() + timedelta(days=60)).isoformat()
FILES = (
    hold.DEFAULT_WAIVER_PATH,
    hold.TOOLCHAIN_PATH,
    hold.WORKFLOW_TOOLCHAIN_PATH,
    hold.RECORD_PATH,
)


def _row(path: str, issues: list[str], *, cases: int = 1, error=None) -> dict:
    validate = {
        "passed": not issues,
        "validators": {
            "ci": {
                "passed": not issues,
                "issues": issues,
                "error": error or (issues[0] if issues else None),
            }
        },
    }
    companion = {"present": True, "passed": True, "cases": cases, "failures": []}
    return {
        "path": path,
        "passed": not issues,
        "fingerprint": fingerprint_outcome(validate, companion),
        "outcome": json.loads(canonicalize_outcome(validate, companion)),
    }


def _ledger(rows: list[dict]) -> bytes:
    return (
        "# burn-down\nvalidate_failures:\n"
        + "".join(
            f'  "{row["path"]}":\n    active:\n'
            f'      fingerprint: "{row["fingerprint"]}"\n'
            '      owner: "@owner"\n'
            '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
            f'      expires: "{_EXPIRES}"\n'
            for row in rows
        )
    ).encode()


def _workflow(hold_commit: str, *, mode: str = "main", engine: str = "e") -> bytes:
    return (
        f'[workflow_toolchain]\naxiom_rules_engine_ref = "{engine * 40}"\n'
        f'encoder_verifier = "{mode}"\nencoder_verifier_hold = "{hold_commit}"\n'
        f'shared_workflow_ref = "{"d" * 40}"\n'
    ).encode()


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


class Case:
    """A rules checkout at the old hold, and the change that moves the hold."""

    def __init__(self, tmp_path: Path, before=None, after=None):
        self.tmp = tmp_path
        self.root = tmp_path / "rulespec-us"
        self.before = before or [_row(MODULE, [KNOWN]), _row(SECOND, [KNOWN, "x"])]
        self.after = after or [_row(MODULE, [FOUND, KNOWN]), self.before[1]]
        self.base_ledger = _ledger(self.before)
        for path in (MODULE, SECOND):
            self.write(path, f"format: rulespec/v1\n# {path}\n".encode())
        self.write("us-az/policies/care.test.yaml", b"cases: []\n")
        self.write(hold.DEFAULT_WAIVER_PATH, self.base_ledger)
        self.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow(OLD))
        self.write(
            hold.TOOLCHAIN_PATH,
            b'[toolchain]\naxiom_corpus_release = "r"\n'
            b'validation_waiver_set_sha256 = "'
            + hashlib.sha256(self.base_ledger).hexdigest().encode()
            + b'"\n',
        )
        _git(self.tmp, "init", "-q", str(self.root))
        _git(self.root, "config", "user.name", "t")
        _git(self.root, "config", "user.email", "t@example.org")
        self.base = self.commit()

    def write(self, path: str, raw: bytes) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)

    def read(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def commit(self) -> str:
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "--allow-empty", "-m", "c")
        return _git(self.root, "rev-parse", "HEAD")

    def reports(self, name: str, rows: list[dict]) -> list[Path]:
        # One report for each module, as a partitioned measurement writes them.
        files = []
        for index, row in enumerate(rows):
            file = self.tmp / f"{name}-{index}.json"
            file.write_text(json.dumps({"success": True, "modules": [row]}))
            files.append(file)
        return files

    def args(self, **change) -> Namespace:
        values = {
            "root": self.root,
            "base_measurements": self.reports("old", self.before),
            "head_measurements": self.reports("new", self.after),
            "head_hold": NEW,
        }
        return Namespace(**(values | change))

    def build(self) -> Case:
        assert hold.run_hold_restate(self.args()) == 0
        return self

    def record(self) -> dict:
        return json.loads(self.read(hold.RECORD_PATH))

    def set_record(self, record: dict) -> None:
        self.write(hold.RECORD_PATH, hold.record_bytes(record))

    def set_ledger(self, raw: bytes) -> None:
        """Write a head ledger with its digest, as any author can."""
        toolchain = self.read(hold.TOOLCHAIN_PATH)
        old = hashlib.sha256(self.read(hold.DEFAULT_WAIVER_PATH)).hexdigest()
        new = hashlib.sha256(raw).hexdigest()
        self.write(hold.TOOLCHAIN_PATH, toolchain.replace(old.encode(), new.encode()))
        self.write(hold.DEFAULT_WAIVER_PATH, raw)

    def guard(self, *, head: bool = True) -> tuple[str, list[str]]:
        self.commit()
        changed = _git(self.root, "diff", "--name-only", self.base, "HEAD").split()
        return cli._guard_manifest_waiver_set_identity(
            self.root,
            base_ref=self.base,
            head_ref="HEAD" if head else None,
            changed=changed,
            protected=[],
            roots=("us-az",),
            current_waiver_set_sha256=hashlib.sha256(
                self.read(hold.DEFAULT_WAIVER_PATH)
            ).hexdigest(),
        )

    def audit_issues(self, *, verifier_commit: str = NEW) -> list[str]:
        return hold.audit_hold_restate_issues(
            self.root, base_ledger=self.base_ledger, verifier_commit=verifier_commit
        )

    def assert_refused(self, text: str, *, by_audit: bool = True) -> None:
        _sha, issues = self.guard()
        assert any(text in issue for issue in issues), issues
        assert all(issue.check == hold.HOLD_RESTATE_INVALID.id for issue in issues)
        if by_audit:
            assert any(text in issue for issue in self.audit_issues())


@pytest.fixture
def case(tmp_path):
    return Case(tmp_path).build()


# The command and the accepted change ---------------------------------------


@pytest.mark.parametrize("head", [True, False])
def test_the_measured_difference_is_restated_and_admitted(case, head, capsys):
    record = case.record()
    (entry,) = record["modules"]
    assert entry["path"] == MODULE
    assert (entry["base"]["verifier"], entry["head"]["verifier"]) == (OLD, NEW)
    assert entry["added_findings"] == [{"validator": "ci", "finding": FOUND}]
    assert case.read(hold.DEFAULT_WAIVER_PATH) == case.base_ledger.replace(
        case.before[0]["fingerprint"].encode(), case.after[0]["fingerprint"].encode()
    )
    assert case.read(hold.WORKFLOW_TOOLCHAIN_PATH) == _workflow(NEW)
    # The manifests keep the identity of the protected-base ledger.
    assert case.guard(head=head) == (hashlib.sha256(case.base_ledger).hexdigest(), [])
    assert case.audit_issues() == []


def test_the_change_may_adopt_the_shared_workflow(case):
    raw = _workflow(NEW).replace(b"d" * 40, b"c" * 40)
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, raw)
    case.write(".github/workflows/repository-checks.yml", b"on: push\n")
    assert case.guard()[1] == []


def test_a_later_hold_move_replaces_the_record(case):
    case.commit()
    case.base = _git(case.root, "rev-parse", "HEAD")
    case.base_ledger = case.read(hold.DEFAULT_WAIVER_PATH)
    case.before, later = case.after, _row(SECOND, [KNOWN, "x", FOUND])
    case.after = [case.before[0], later]
    third = "3" * 40
    assert hold.run_hold_restate(case.args(head_hold=third)) == 0
    assert [entry["path"] for entry in case.record()["modules"]] == [SECOND]
    assert case.guard()[1] == []
    assert case.audit_issues(verifier_commit=third) == []


# Known-bad changes ----------------------------------------------------------


@pytest.mark.parametrize("path", [MODULE, "us-az/policies/care.test.yaml"])
def test_a_restate_with_changed_module_bytes_is_refused(case, path):
    case.write(path, case.read(path) + b"# changed\n")
    case.assert_refused("its bytes are not the measured bytes")
    assert any(path in issue for issue in case.guard()[1])


def test_changed_module_bytes_are_refused_when_the_record_follows_them(case):
    # The author measures the changed module: only the base side differs.
    changed = case.read(MODULE) + b"# changed\n"
    case.write(MODULE, changed)
    record = case.record()
    record["modules"][0]["module_sha256"] = hashlib.sha256(changed).hexdigest()
    case.set_record(record)
    case.assert_refused("its bytes are not the measured bytes", by_audit=False)


def test_an_added_companion_test_is_refused(tmp_path):
    before = [_row(MODULE, [KNOWN]), _row(SECOND, [KNOWN])]
    case = Case(tmp_path, before, [before[0], _row(SECOND, [KNOWN, FOUND])]).build()
    assert case.record()["modules"][0]["companion_sha256"] is None
    case.write("us-az/policies/other.test.yaml", b"cases: []\n")
    case.assert_refused("its bytes are not the measured bytes")


def test_a_ledger_change_that_the_record_omits_is_refused(case):
    raw = case.read(hold.DEFAULT_WAIVER_PATH)
    other = case.before[1]["fingerprint"].encode()
    case.set_ledger(raw.replace(other, b"sha256:" + b"9" * 64))
    case.assert_refused("with exactly the fingerprints of the record replaced")


def test_a_record_that_the_ledger_does_not_hold_is_refused(case):
    record = case.record()
    extra = copy.deepcopy(record["modules"][0])
    extra["path"] = SECOND
    extra["module_sha256"] = hashlib.sha256(case.read(SECOND)).hexdigest()
    extra["companion_sha256"] = None
    extra["base"] |= {k: case.before[1][k] for k in ("fingerprint", "outcome")}
    row = _row(SECOND, [KNOWN, "x", FOUND])
    extra["head"] |= {k: row[k] for k in ("fingerprint", "outcome")}
    record["modules"].append(extra)
    case.set_record(record)
    case.assert_refused("with exactly the fingerprints of the record replaced")


def test_a_record_of_a_module_without_a_waiver_is_refused(case):
    record = case.record()
    extra = copy.deepcopy(record["modules"][0]) | {"path": "us-az/policies/new.yaml"}
    extra["companion_sha256"] = None
    case.write("us-az/policies/new.yaml", case.read(MODULE))
    case.base = case.commit()
    record["modules"].append(extra)
    case.set_record(record)
    assert any(
        "is not the failure that the protected-base ledger waives" in issue
        for issue in case.audit_issues()
    )


@pytest.mark.parametrize("change", ["owner", "expires", "added", "removed", "comment"])
def test_any_other_ledger_change_is_refused(case, change):
    raw = case.read(hold.DEFAULT_WAIVER_PATH)
    head = case.after[0]
    later = (date.today() + timedelta(days=90)).isoformat()
    case.set_ledger(
        {
            "owner": raw.replace(b'"@owner"', b'"@other"', 1),
            "expires": raw.replace(_EXPIRES.encode(), later.encode(), 1),
            "added": _ledger(
                [head, case.after[1], _row("us-az/policies/z.yaml", [KNOWN])]
            ),
            "removed": _ledger([head]),
            "comment": raw.replace(b"# burn-down", b"# burned"),
        }[change]
    )
    case.write("us-az/policies/z.yaml", b"x: 1\n") if change == "added" else None
    case.assert_refused("with exactly the fingerprints of the record replaced")


def _swap_head(case: Case, row: dict, added: list[dict]) -> None:
    record = case.record()
    old = record["modules"][0]["head"]["fingerprint"]
    record["modules"][0]["head"] |= {k: row[k] for k in ("fingerprint", "outcome")}
    record["modules"][0]["added_findings"] = added
    case.set_record(record)
    raw = case.read(hold.DEFAULT_WAIVER_PATH)
    case.set_ledger(raw.replace(old.encode(), row["fingerprint"].encode()))


@pytest.mark.parametrize(
    ("before", "after", "message"),
    [
        # The finding is gone: the module got better, or the check got weaker.
        ([KNOWN, "x"], [KNOWN], "no longer reports a finding"),
        # One finding is gone and another one came.
        ([KNOWN, "x"], [KNOWN, FOUND], "no longer reports a finding"),
        # The text of a finding changed.
        ([KNOWN, "x"], [KNOWN, "x."], "no longer reports a finding"),
        # The same finding twice became once.
        ([KNOWN, "x", "x"], [KNOWN, "x", FOUND], "no longer reports a finding"),
    ],
)
def test_a_removed_finding_is_not_a_restate(tmp_path, before, after, message):
    rows = [_row(MODULE, before), _row(SECOND, [KNOWN])]
    case = Case(tmp_path, rows, [_row(MODULE, [*before, "new"]), rows[1]]).build()
    # The command refuses the measurement, and the guard and the audit refuse
    # the same change written by hand.
    _swap_head(case, _row(MODULE, after), [{"validator": "ci", "finding": FOUND}])
    case.assert_refused(message)
    with pytest.raises(RestateRefused, match=message):
        hold.added_findings(MODULE, rows[0]["outcome"], _row(MODULE, after)["outcome"])


def test_only_added_findings_count_as_a_difference():
    base = _row(MODULE, [KNOWN])["outcome"]
    for row, message in (
        (_row(MODULE, [KNOWN]), "adds no finding"),
        (_row(MODULE, [KNOWN, FOUND], cases=2), "companion test result differs"),
        (_row(MODULE, [KNOWN, FOUND], error="other"), "is no finding of it"),
    ):
        with pytest.raises(RestateRefused, match=message):
            hold.added_findings(MODULE, base, row["outcome"])
    twice = _row(MODULE, [KNOWN, FOUND, FOUND])["outcome"]
    assert len(hold.added_findings(MODULE, base, twice)) == 2


def _validator(error: str | None, *issues: str) -> dict:
    return {"error": error, "issues": sorted(issues)}


def test_the_own_error_text_of_a_validator_is_a_finding():
    base = _row(MODULE, [KNOWN])["outcome"]
    own = _validator("engine: crashed", "x")
    base["validate"]["validators"]["compile"] = own
    for compiled, message in (
        # The approved error text is gone behind a new one.
        (_validator("new", "new", "x"), "no longer reports a finding"),
        (_validator(None, "new", "x"), "no longer reports a finding"),
        # The new verifier stops on another error of its own.
        (_validator("engine: other", "engine: crashed", "x"), "is no finding of it"),
    ):
        head = copy.deepcopy(base)
        head["validate"]["validators"]["compile"] = compiled
        with pytest.raises(RestateRefused, match=message):
            hold.added_findings(MODULE, base, head)
    head = copy.deepcopy(base)
    head["validate"]["validators"]["compile"] = _validator(
        "engine: crashed", "new", "x"
    )
    assert hold.added_findings(MODULE, base, head) == [
        {"validator": "compile", "finding": "new"}
    ]
    # A validator that fails without a finding cannot be measured.
    head["validate"]["validators"]["proof"] = _validator(None)
    with pytest.raises(RestateRefused, match="with no error and no finding"):
        hold.added_findings(MODULE, base, head)
    # The whole failing validator is gone.
    with pytest.raises(RestateRefused, match="no longer reports a finding"):
        hold.added_findings(MODULE, base, _row(MODULE, [KNOWN, FOUND])["outcome"])


def test_a_module_that_failed_only_its_companion_test_can_gain_a_finding(tmp_path):
    def row(issues):
        row = _row(SECOND, issues)
        failure = {"case": "c", "file": "other.test.yaml", "message": "m"}
        row["outcome"]["companion"] |= {"passed": False, "failures": [failure]}
        row["passed"] = False
        row["fingerprint"] = fingerprint_canonical_outcome(row["outcome"])
        return row

    first = _row(MODULE, [KNOWN])
    case = Case(tmp_path, [first, row([])], [first, row([FOUND])]).build()
    assert case.guard()[1] == [] == case.audit_issues()
    case.after[1]["outcome"]["companion"]["failures"][0]["message"] = "other"
    with pytest.raises(RestateRefused, match="no longer reports a finding"):
        hold.added_findings(SECOND, case.before[1]["outcome"], case.after[1]["outcome"])


def test_the_manifests_are_judged_against_the_protected_base_ledger(case, monkeypatch):
    remembered = []
    monkeypatch.setattr(cli, "_remember_validation_waiver_ledger", remembered.append)
    assert case.guard()[1] == []
    assert remembered == [case.base_ledger]


def test_a_module_that_passes_at_the_new_hold_is_no_restate(case):
    _swap_head(case, _row(MODULE, []), [])
    case.assert_refused("no longer reports a finding")


def _edit(record: dict, change: str) -> dict:
    entry = record["modules"][0]
    if change == "outcome":
        entry["head"]["outcome"]["validate"]["validators"]["ci"]["issues"] = ["y"]
    elif change == "base outcome":
        row = _row(MODULE, [FOUND])
        entry["base"] |= {k: row[k] for k in ("fingerprint", "outcome")}
        entry["added_findings"] = [{"validator": "ci", "finding": KNOWN}]
    elif change == "findings":
        entry["added_findings"] = []
    elif change == "base verifier":
        entry["base"]["verifier"] = "3" * 40
    elif change == "head verifier":
        entry["head"]["verifier"] = "3" * 40
    elif change == "no verifier":
        del entry["base"]["verifier"]
    elif change == "field":
        entry["note"] = "x"
    elif change == "repeated":
        record["modules"].append(entry)
    elif change == "empty":
        record["modules"] = []
    elif change == "schema":
        record["schema"] = "v0"
    return record


@pytest.mark.parametrize(
    ("change", "message", "by_audit"),
    [
        ("outcome", "does not hash to its fingerprint", True),
        ("base outcome", "is not the failure that the protected-base", True),
        ("findings", "added_findings is not the measured difference", True),
        # The audit does not see the hold of the protected base.
        ("base verifier", "names other verifier commits", False),
        ("head verifier", "names other verifier commits", True),
        ("no verifier", "base must hold", True),
        ("field", "a module entry must hold", True),
        ("repeated", "must list each module once, in order", True),
        ("empty", "is not a axiom-encode/verifier-hold-restate/v1 record", True),
        ("schema", "is not a axiom-encode/verifier-hold-restate/v1 record", True),
    ],
)
def test_a_record_that_does_not_prove_the_change_is_refused(
    case, change, message, by_audit
):
    case.set_record(_edit(case.record(), change))
    case.assert_refused(message, by_audit=by_audit)


def test_a_record_has_one_spelling(case):
    raw = case.read(hold.RECORD_PATH)
    for other in (
        raw + b"\n",
        raw.replace(b'"schema"', b'"schema": "v0",\n  "schema"', 1),
        json.dumps(json.loads(raw)).encode(),
    ):
        with pytest.raises(RestateRefused, match="canonical form"):
            hold.parse_record(other)
    for other in (b"{", b"\xff", b"[" * 100_000, b'{"a": "\\ud800"}'):
        with pytest.raises(RestateRefused, match="is not JSON"):
            hold.parse_record(other)


def _strict(case: Case) -> None:
    """The ordinary ledger rule judges the change and refuses it."""
    _sha, issues = case.guard()
    assert issues and "post-apply waiver retirement is invalid" in issues[0], issues


def test_a_hold_move_with_a_ledger_change_and_no_record_is_refused(case):
    (case.root / hold.RECORD_PATH).unlink()
    _strict(case)
    (issue,) = case.audit_issues()
    assert f"needs {hold.RECORD_PATH}" in issue


def test_a_deleted_record_is_refused(case):
    # A plain revert of a hold restate.
    case.base = case.commit()
    case.set_ledger(case.base_ledger)
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow(OLD))
    (case.root / hold.RECORD_PATH).unlink()
    case.assert_refused(f"needs {hold.RECORD_PATH}", by_audit=False)


def test_a_record_of_an_earlier_hold_move_does_not_admit_a_ledger_change(case):
    case.base = case.commit()
    case.base_ledger = case.read(hold.DEFAULT_WAIVER_PATH)
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow("3" * 40))
    raw = case.read(hold.DEFAULT_WAIVER_PATH)
    other = case.before[1]["fingerprint"].encode()
    case.set_ledger(raw.replace(other, b"sha256:" + b"9" * 64))
    _strict(case)
    (issue,) = case.audit_issues(verifier_commit="3" * 40)
    assert "names other verifier commits" in issue


@pytest.mark.parametrize("ledger", [True, False])
def test_the_record_cannot_change_without_a_move_of_the_hold(case, ledger):
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow(OLD))
    if not ledger:
        case.set_ledger(case.base_ledger)
    case.assert_refused("in a change that moves encoder_verifier_hold", by_audit=False)


def test_no_other_file_rides_with_the_restate(case):
    case.write("programs/us-az/snap.yaml", b"x: 1\n")
    case.assert_refused("cannot also change programs/us-az/snap.yaml", by_audit=False)


def test_the_toolchain_changes_only_its_ledger_digest(case):
    raw = case.read(hold.TOOLCHAIN_PATH)
    case.write(hold.TOOLCHAIN_PATH, raw.replace(b'"r"', b'"s"'))
    case.assert_refused("may change only its ledger digest", by_audit=False)


def test_the_guard_judges_the_ledger_of_the_checkout(case):
    case.commit()
    issues = hold.guard_hold_restate_issues(
        at_base=lambda path: cli._guard_commit_file_bytes(case.root, case.base, path),
        at_head=lambda path: cli._guard_commit_file_bytes(case.root, "HEAD", path),
        changed=FILES,
        checkout_ledger_sha256="0" * 64,
    )
    assert len(issues) == 1 and "differs from the head Git blob" in issues[0]


def test_the_audit_refuses_a_verifier_that_the_change_does_not_hold(case):
    (issue,) = case.audit_issues(verifier_commit=OLD)
    assert "the running verifier is not the held verifier" in issue
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow(NEW, mode="pinned"))
    (issue,) = case.audit_issues()
    assert "the running verifier is not the held verifier" in issue


@pytest.mark.parametrize("verifier", ["main", None, NEW])
def test_the_audit_refuses_an_invalid_base_verifier(case, verifier):
    # The audit does not see the protected hold, so it checks the form.
    record = case.record()
    record["modules"][0]["base"]["verifier"] = verifier
    case.set_record(record)
    (issue,) = case.audit_issues()
    assert "the base verifier is invalid" in issue


# The guard entry point --------------------------------------------------------


def _guard_entry(case: Case, *, all_files: bool) -> list[str]:
    case.commit()
    ledger = hashlib.sha256(case.read(hold.DEFAULT_WAIVER_PATH)).hexdigest()
    with (
        patch.object(cli, "load_rulespec_toolchain"),
        patch.object(cli, "load_rulespec_local_corpus_release"),
        patch.object(cli, "verify_rulespec_validation_waiver_set", return_value=ledger),
    ):
        return cli._guard_generated_change_issues(
            case.root, corpus_path=case.tmp, base_ref=case.base, all_files=all_files
        )


def test_the_guard_applies_the_rule_in_both_modes(case):
    # Without --all, a change without RuleSpec files is otherwise not judged.
    assert _guard_entry(case, all_files=False) == []
    case.write(hold.RECORD_PATH, b"garbage")
    for all_files in (False, True):
        (issue,) = _guard_entry(case, all_files=all_files)
        assert "is not JSON" in issue


def test_the_guard_leaves_a_change_without_a_record_to_the_other_rules(tmp_path):
    # A plain hold move beside an exact retirement of a repaired module.
    case = Case(tmp_path)
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow(NEW))
    case.set_ledger(_ledger(case.before[:1]))
    case.write(SECOND, b"format: rulespec/v1\n# repaired\n")
    case.commit()
    changed = _git(case.root, "diff", "--name-only", case.base, "HEAD").split()
    sha, issues = cli._guard_manifest_waiver_set_identity(
        case.root,
        base_ref=case.base,
        head_ref="HEAD",
        changed=changed,
        protected=[SECOND],
        roots=("us-az",),
        current_waiver_set_sha256=hashlib.sha256(
            case.read(hold.DEFAULT_WAIVER_PATH)
        ).hexdigest(),
    )
    assert (sha, issues) == (hashlib.sha256(case.base_ledger).hexdigest(), [])


def test_an_unreadable_hold_is_a_refusal_in_diff_mode(case, monkeypatch):
    def unreadable(*_args):
        raise RuntimeError("refused query")

    monkeypatch.setattr(cli, "_guard_commit_file_bytes", unreadable)
    (issue,) = _guard_entry(case, all_files=False)
    assert "cannot read the kind of ledger change: refused query" in issue


def test_a_hold_move_carries_no_retirement_and_no_repaired_module(case):
    # Each of the two is legal alone. Together, the record cannot show which
    # change removed the finding.
    case.set_ledger(_ledger(case.after[:1]))
    case.write(SECOND, b"format: rulespec/v1\n# repaired\n")
    case.assert_refused("with exactly the fingerprints", by_audit=False)
    case.assert_refused(f"cannot also change {SECOND}", by_audit=False)


def test_no_record_rides_with_a_migration_receipt(case):
    with patch.object(
        cli, "_guard_migration_waiver_transition_issues", return_value=[]
    ):
        case.assert_refused(
            "in a change that moves encoder_verifier_hold", by_audit=False
        )
        (case.root / hold.RECORD_PATH).unlink()
        assert case.guard()[1] == []


# What counts as a move of the hold ------------------------------------------


@pytest.mark.parametrize(
    ("base", "head"),
    [
        (_workflow(OLD), _workflow(OLD)),
        (_workflow(OLD, mode="pinned"), _workflow(NEW, mode="pinned")),
        (_workflow(OLD, mode="pinned"), _workflow(NEW)),
        (_workflow(OLD), _workflow(NEW, mode="pinned")),
        (_workflow(OLD), _workflow(NEW, engine="f")),
        (_workflow(OLD), _workflow(NEW) + b'extra = "x"\n'),
        (_workflow(OLD) + b"flag = 1\n", _workflow(NEW) + b"flag = true\n"),
        (_workflow("main"), _workflow(NEW)),
        (_workflow(OLD), _workflow(NEW[:39])),
        (None, _workflow(NEW)),
        (_workflow(OLD), None),
        (_workflow(OLD), b"\xff"),
        (_workflow(OLD), b"workflow_toolchain = 1\n"),
        (_workflow(OLD), _workflow(NEW) + b"[other]\nx = 1\n"),
    ],
)
def test_only_a_hold_that_moves_alone_is_a_move(base, head):
    assert hold.verifier_hold_move(base, head) is None
    assert hold.verifier_hold_move(_workflow(OLD), _workflow(NEW)) == (OLD, NEW)


def test_an_engine_move_with_the_hold_admits_no_restate(case):
    case.write(hold.WORKFLOW_TOOLCHAIN_PATH, _workflow(NEW, engine="f"))
    case.assert_refused("in a change that moves encoder_verifier_hold", by_audit=False)
    (case.root / hold.RECORD_PATH).unlink()
    _sha, issues = case.guard()
    assert issues and "post-apply waiver retirement is invalid" in issues[0]


# The command refuses what it cannot prove ------------------------------------


def _refused(case: Case, message: str, **change) -> None:
    before = {path: (case.root / path).exists() for path in FILES}
    ledger = case.read(hold.DEFAULT_WAIVER_PATH)
    with pytest.raises(RestateRefused, match=message):
        hold.run_hold_restate(case.args(**change))
    assert {path: (case.root / path).exists() for path in FILES} == before
    assert case.read(hold.DEFAULT_WAIVER_PATH) == ledger


def test_the_command_refuses_an_incomplete_measurement(tmp_path):
    case = Case(tmp_path)
    _refused(
        case,
        "1 waived modules have no measurement at the new hold",
        head_measurements=case.reports("part", case.after[:1]),
    )
    _refused(
        case,
        "has no measurement at the present hold",
        base_measurements=case.reports("part", case.before[1:]),
    )


def test_the_command_refuses_other_differences(tmp_path):
    before = [_row(MODULE, [KNOWN, "x"]), _row(SECOND, [KNOWN])]
    for index, (rows, message) in enumerate(
        (
            ([_row(MODULE, [KNOWN]), before[1]], "no longer reports a finding"),
            ([_row(MODULE, []), before[1]], "passes at the new hold"),
            (before, "no waived module fails differently"),
        )
    ):
        folder = tmp_path / str(index)
        folder.mkdir()
        _refused(Case(folder, before, rows), message)


def test_the_command_refuses_a_pending_only_module_that_fails(tmp_path, monkeypatch):
    case = Case(tmp_path)
    raw = case.read(hold.DEFAULT_WAIVER_PATH)
    at = raw.index(f'"{SECOND}"'.encode())
    raw = raw[:at] + raw[at:].replace(b"    active:", b"    pending:")
    case.write(hold.DEFAULT_WAIVER_PATH, raw)
    _refused(case, "a module with no active waiver fails")
    passes = [case.after[0], _row(SECOND, [])]
    monkeypatch.setattr(hold, "RECORD_BYTES_LIMIT", 1500)
    _refused(
        case, "exceeds 1500 bytes", head_measurements=case.reports("passes", passes)
    )


def test_the_command_refuses_a_base_measurement_of_another_ledger(tmp_path):
    case = Case(tmp_path)
    other = [_row(MODULE, [FOUND]), case.before[1]]
    _refused(
        case,
        "is not the failure that the ledger waives",
        base_measurements=case.reports("other", other),
        head_measurements=case.reports(
            "both", [_row(MODULE, [FOUND, KNOWN, "z"]), case.before[1]]
        ),
    )


def test_the_command_refuses_a_report_it_cannot_trust(tmp_path):
    case = Case(tmp_path)
    forged = copy.deepcopy(case.after[0]) | {"fingerprint": "sha256:" + "0" * 64}
    _refused(
        case,
        "the outcome is not its fingerprint",
        head_measurements=case.reports("forged", [forged, case.after[1]]),
    )
    _refused(
        case,
        "two measurements differ",
        head_measurements=[
            *case.reports("new", case.after),
            *case.reports("again", [case.before[0]]),
        ],
    )
    failed = tmp_path / "failed.json"
    failed.write_text(json.dumps({"success": False, "error": "x"}))
    _refused(case, "not a successful fingerprint report", head_measurements=[failed])
    _refused(case, "the hold does not move", head_hold=OLD)
    _refused(case, "the hold does not move", head_hold="main")


def test_the_command_reports_a_refusal_with_exit_code_2(tmp_path, capsys):
    case = Case(tmp_path)
    arguments = ["axiom-encode", "validation-waivers", "hold-restate"]
    arguments += ["--root", str(case.root), "--head-hold", OLD]
    for side, rows in (("base", case.before), ("head", case.after)):
        for file in case.reports(side, rows):
            arguments += [f"--{side}-measurement", str(file)]
    with patch("sys.argv", arguments), pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 2
    arguments[arguments.index("--head-hold") + 1] = NEW
    with patch("sys.argv", arguments), pytest.raises(SystemExit) as stop:
        cli.main()
    assert stop.value.code == 0
    assert f"{MODULE}: ci: {FOUND}" in capsys.readouterr().out
    assert case.guard()[1] == []


# The audit ------------------------------------------------------------------


def _audit(case: Case, observed: list[dict], *, changed=FILES, **change) -> int:
    from tests.test_validation_waiver_audit_cli import _audit_args, _bound_corpus

    base_file, changed_file = case.tmp / "base.yaml", case.tmp / "changed.txt"
    base_file.write_bytes(case.base_ledger)
    changed_file.write_text("".join(f"{path}\n" for path in changed))
    # This also writes a toolchain that pins the corpus fixture.
    args = _audit_args(
        case.root, base_file, changed_file, _bound_corpus(case.tmp, case.root)
    )
    defaults = {"verifier_hold_restate": True, "verifier_commit": NEW}
    for key, value in (defaults | change).items():
        setattr(args, key, value)
    with (
        patch.object(
            cli,
            "_fingerprint_validation_waiver_modules_parallel",
            return_value=copy.deepcopy(observed),
        ),
        patch.object(
            cli, "_fingerprint_validation_waiver_modules", return_value=observed
        ),
    ):
        return cli._cmd_validation_waivers_audit(args)


def test_the_audit_requires_the_observed_set_to_equal_the_record(case, capsys):
    assert _audit(case, case.after) == 0
    capsys.readouterr()
    # Missing record: the new verifier refuses a second module differently.
    second = [case.after[0], _row(SECOND, [KNOWN, "x", FOUND])]
    assert _audit(case, second) == 1
    assert f"{SECOND}: validation failure fingerprint drifted" in (
        capsys.readouterr().out
    )
    # Extra record: the new verifier observes the approved failure.
    assert _audit(case, case.before) == 1
    assert f"{MODULE}: validation failure fingerprint drifted" in (
        capsys.readouterr().out
    )


def test_the_audit_refuses_a_restate_without_its_record_and_flag(case, capsys):
    assert _audit(case, case.after, verifier_hold_restate=False) != 0
    capsys.readouterr()
    case.set_record(_edit(case.record(), "findings"))
    assert _audit(case, case.after) != 0
    assert "added_findings is not the measured difference" in capsys.readouterr().out


def test_the_shadow_selection_does_not_judge_a_hold_restate(case, capsys):
    shadow = case.tmp / "shadow.json"
    assert _audit(case, case.after, incremental_shadow_report=shadow) == 0
    record = json.loads(shadow.read_text())
    assert record["verdict"] == "inconclusive"
    assert "a verifier restate requires the full audit" in json.dumps(record)


def test_the_audit_flag_needs_the_full_scope_and_the_files(case):
    with pytest.raises(ValueError, match="requires --scope full"):
        _audit(case, case.after, scope="incremental")
    with pytest.raises(ValueError, match="requires --verifier-commit"):
        _audit(case, case.after, verifier_commit=None)
    with pytest.raises(ValueError, match="cannot be used with --verifier-restate"):
        _audit(case, case.after, verifier_restate=True)
    for missing in (FILES[0], FILES[2], FILES[3]):
        with pytest.raises(ValueError, match="requires a change of"):
            _audit(case, case.after, changed=set(FILES) - {missing})
