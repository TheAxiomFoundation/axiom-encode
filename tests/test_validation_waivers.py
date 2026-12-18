"""Tests for strict, protected-base validation failure waivers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from types import MappingProxyType

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from axiom_encode.checks import ValidationIssue
from axiom_encode.validation_waivers import (
    MAX_WAIVER_DAYS,
    ValidationWaiverSet,
    WaiverEntry,
    WaiverMetadata,
    WaiverSchemaError,
    canonicalize_outcome,
    corpus_release_repin_ledger_change_issues,
    corpus_release_repin_transition_issues,
    fingerprint_outcome,
    load_validation_waivers,
    protected_base_transition_issues,
)

TODAY = date(2026, 7, 10)
EXPIRY = (TODAY + timedelta(days=MAX_WAIVER_DAYS)).isoformat()
PATH = "us/statutes/26/1.yaml"
OTHER_PATH = "us-ca/regulations/mpp/1.yaml"
PROGRAM_PATH = "us/programs/snap/fy-2026.yaml"


def _metadata(
    marker: str = "a",
    *,
    expires: str = EXPIRY,
    owner: str = "@MaxGhenis",
    issue: str = "https://github.com/TheAxiomFoundation/rulespec-us/issues/782",
) -> WaiverMetadata:
    return WaiverMetadata(
        fingerprint=f"sha256:{marker * 64}",
        owner=owner,
        issue=issue,
        expires=expires,
    )


def _entry(path: str, *, active=None, pending=None) -> WaiverEntry:
    return WaiverEntry(path=path, active=active, pending=pending)


def _set(*entries: WaiverEntry) -> ValidationWaiverSet:
    return ValidationWaiverSet(
        MappingProxyType({entry.path: entry for entry in entries})
    )


def _repo(tmp_path: Path, *paths: str) -> Path:
    root = tmp_path / "rulespec-us"
    root.mkdir()
    for path in paths:
        module = root / path
        module.parent.mkdir(parents=True, exist_ok=True)
        module.write_text("format: rulespec/v1\n")
    return root


def _metadata_yaml(
    marker: str = "a",
    *,
    expires: str = EXPIRY,
    issue: str = "https://github.com/TheAxiomFoundation/rulespec-us/issues/782",
) -> str:
    return (
        f'fingerprint: "sha256:{marker * 64}"\n'
        '      owner: "@MaxGhenis"\n'
        f'      issue: "{issue}"\n'
        f'      expires: "{expires}"\n'
    )


def _valid_yaml(*, active: bool = True, pending: bool = False) -> str:
    states = ""
    if active:
        states += "    active:\n      " + _metadata_yaml("a")
    if pending:
        states += "    pending:\n      " + _metadata_yaml("b")
    return f"validate_failures:\n  {PATH}:\n{states}"


def test_requires_file_and_section_but_accepts_empty_mapping(tmp_path: Path):
    root = _repo(tmp_path)
    with pytest.raises(WaiverSchemaError, match="required.*file.*missing"):
        load_validation_waivers(root / "missing.yaml", repo_root=root, today=TODAY)

    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text("shape_issues: []\n")
    with pytest.raises(WaiverSchemaError, match="exactly validate_failures"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)

    waiver_file.write_text("validate_failures: {}\nschema_typo: true\n")
    with pytest.raises(WaiverSchemaError, match="exactly validate_failures"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)

    waiver_file.write_text("validate_failures: {}\n")
    loaded = load_validation_waivers(waiver_file, repo_root=root, today=TODAY)
    assert loaded.active_paths == frozenset()
    assert loaded.pending_paths == frozenset()


@pytest.mark.parametrize("content", ["[]\n", "false\n", "0\n", "''\n"])
def test_rejects_falsy_non_mapping_document_roots(tmp_path: Path, content: str):
    root = _repo(tmp_path)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(content)

    with pytest.raises(WaiverSchemaError, match="document root must be a mapping"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


def test_loads_nested_active_and_pending_with_cross_repo_issue(tmp_path: Path):
    root = _repo(tmp_path, PATH)
    content = _valid_yaml(active=True, pending=False)
    content += "    pending:\n      " + _metadata_yaml(
        "b",
        issue="https://github.com/TheAxiomFoundation/axiom-encode/issues/1036",
    )
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(content)

    loaded = load_validation_waivers(waiver_file, repo_root=root, today=TODAY)

    assert loaded.active_paths == {PATH}
    assert loaded.pending_paths == {PATH}
    assert loaded.entries[PATH].pending.issue.endswith("axiom-encode/issues/1036")


def test_rejects_composition_specs_from_atomic_validation_waivers(tmp_path: Path):
    root = _repo(tmp_path, PROGRAM_PATH)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(_valid_yaml().replace(PATH, PROGRAM_PATH))

    with pytest.raises(WaiverSchemaError, match="unsafe"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (f"validate_failures:\n  - {PATH}\n", "must be a mapping"),
        (
            f"validate_failures:\n  {PATH}:\n    fingerprint: sha256:{'a' * 64}\n",
            "active and/or pending",
        ),
        (
            f"validate_failures:\n  {PATH}:\n    active:\n"
            f"      fingerprint: sha256:{'a' * 64}\n"
            '      owner: "@MaxGhenis"\n'
            '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/782"\n',
            "must contain exactly",
        ),
        (
            _valid_yaml().replace('fingerprint: "sha256:', 'fingerprint: "sha512:', 1),
            "fingerprint must be",
        ),
        (
            _valid_yaml().replace('owner: "@MaxGhenis"', 'owner: "MaxGhenis"'),
            "@GitHub-login",
        ),
        (
            _valid_yaml().replace(
                "https://github.com/TheAxiomFoundation/rulespec-us/issues/782",
                "https://github.com/OtherOrg/repo/issues/1",
            ),
            "Axiom Foundation GitHub issue URL",
        ),
        (
            _valid_yaml().replace(f'expires: "{EXPIRY}"', f"expires: {EXPIRY}"),
            "quoted YYYY-MM-DD",
        ),
    ],
)
def test_rejects_legacy_flat_or_malformed_records(
    tmp_path: Path, content: str, message: str
):
    root = _repo(tmp_path, PATH)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(content)

    with pytest.raises(WaiverSchemaError, match=message):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


def test_expiry_is_strictly_future_and_at_most_ninety_days(tmp_path: Path):
    root = _repo(tmp_path, PATH)
    waiver_file = root / "known-validation-gaps.yaml"

    waiver_file.write_text(_valid_yaml())
    assert (
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)
        .entries[PATH]
        .active.expires
        == EXPIRY
    )

    waiver_file.write_text(_valid_yaml().replace(EXPIRY, TODAY.isoformat()))
    with pytest.raises(WaiverSchemaError, match="expired"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)

    too_far = (TODAY + timedelta(days=MAX_WAIVER_DAYS + 1)).isoformat()
    waiver_file.write_text(_valid_yaml().replace(EXPIRY, too_far))
    with pytest.raises(WaiverSchemaError, match="within 90 days"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


@pytest.mark.parametrize(
    "content",
    [
        f"validate_failures:\n  {PATH}: {{}}\n  {PATH}: {{}}\n",
        "validate_failures: &waivers {}\ncopy: *waivers\n",
        f"validate_failures:\n  {PATH}:\n    <<: {{}}\n    active:\n"
        f"      {_metadata_yaml()}",
    ],
)
def test_rejects_duplicate_keys_aliases_anchors_and_merges(
    tmp_path: Path, content: str
):
    root = _repo(tmp_path, PATH)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(content)

    with pytest.raises(WaiverSchemaError):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "/us/statutes/26/1.yaml",
        "us/statutes/../1.yaml",
        "us\\statutes\\26\\1.yaml",
        "US/statutes/26/1.yaml",
        "us/sources/26/1.yaml",
        "us/statutes/26/1.test.yaml",
        "us/statutes/26/\u202e1.yaml",
    ],
)
def test_rejects_noncanonical_module_paths(tmp_path: Path, unsafe_path: str):
    root = _repo(tmp_path, PATH)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(_valid_yaml().replace(PATH, unsafe_path))

    with pytest.raises(WaiverSchemaError, match="unsafe"):
        load_validation_waivers(
            waiver_file, repo_root=root, today=TODAY, require_paths=False
        )


def test_rejects_control_characters_that_could_inject_active_path_lines(
    tmp_path: Path,
):
    root = _repo(tmp_path, PATH)
    waiver_file = root / "known-validation-gaps.yaml"
    injected = '"us/statutes/inject\\nus/statutes/victim.yaml"'
    waiver_file.write_text(_valid_yaml().replace(PATH, injected))

    with pytest.raises(WaiverSchemaError, match="unsafe"):
        load_validation_waivers(
            waiver_file,
            repo_root=root,
            today=TODAY,
            require_paths=False,
        )


def test_requires_existing_regular_head_paths_but_not_base_paths(tmp_path: Path):
    root = _repo(tmp_path)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(_valid_yaml())

    with pytest.raises(WaiverSchemaError, match="does not exist"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)
    assert load_validation_waivers(
        waiver_file,
        repo_root=root,
        today=TODAY,
        require_paths=False,
    ).active_paths == {PATH}


def test_rejects_symlinked_waiver_file(tmp_path: Path):
    root = _repo(tmp_path, PATH)
    target = root / "waiver-target.yaml"
    target.write_text(_valid_yaml())
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.symlink_to(target.name)

    with pytest.raises(WaiverSchemaError, match="regular file"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


def test_rejects_symlinked_module_path_components(tmp_path: Path):
    root = _repo(tmp_path)
    target_directory = root / "us/statutes/actual"
    target_directory.mkdir(parents=True)
    (target_directory / "1.yaml").write_text("format: rulespec/v1\n")
    (root / "us/statutes/alias").symlink_to(target_directory.name)
    waiver_file = root / "known-validation-gaps.yaml"
    waiver_file.write_text(_valid_yaml().replace(PATH, "us/statutes/alias/1.yaml"))

    with pytest.raises(WaiverSchemaError, match="symlink alias"):
        load_validation_waivers(waiver_file, repo_root=root, today=TODAY)


def test_new_or_changed_pending_is_waiver_only():
    base = _set(_entry(PATH, active=_metadata("a")))
    head = _set(_entry(PATH, active=_metadata("a"), pending=_metadata("b")))

    assert (
        protected_base_transition_issues(
            base,
            head,
            changed_paths={"known-validation-gaps.yaml"},
            today=TODAY,
        )
        == ()
    )
    issues = protected_base_transition_issues(
        base,
        head,
        changed_paths={"known-validation-gaps.yaml", PATH},
        today=TODAY,
    )
    assert any("waiver-only" in issue for issue in issues)


def test_active_can_only_change_by_consuming_exact_base_pending():
    active = _metadata("a")
    pending = _metadata("b")
    base = _set(_entry(PATH, active=active, pending=pending))

    assert (
        protected_base_transition_issues(
            base,
            _set(_entry(PATH, active=pending)),
            changed_paths={PATH, "known-validation-gaps.yaml"},
            today=TODAY,
        )
        == ()
    )
    direct_change = protected_base_transition_issues(
        _set(_entry(PATH, active=active)),
        _set(_entry(PATH, active=pending)),
        changed_paths={PATH, "known-validation-gaps.yaml"},
        today=TODAY,
    )
    assert any("must exactly consume" in issue for issue in direct_change)
    unconsumed = protected_base_transition_issues(
        base,
        _set(_entry(PATH, active=pending, pending=pending)),
        changed_paths={"known-validation-gaps.yaml"},
        today=TODAY,
    )
    assert any("must consume it" in issue for issue in unconsumed)


def test_new_active_without_base_pending_is_rejected_and_removals_are_safe():
    empty = _set()
    new_active = _set(_entry(PATH, active=_metadata("a")))
    assert protected_base_transition_issues(
        empty,
        new_active,
        changed_paths={"known-validation-gaps.yaml"},
        today=TODAY,
    )
    assert (
        protected_base_transition_issues(
            new_active,
            empty,
            changed_paths={"known-validation-gaps.yaml", PATH},
            today=TODAY,
        )
        == ()
    )


def test_expired_base_pending_cannot_be_consumed():
    expired = _metadata("b", expires=(TODAY - timedelta(days=1)).isoformat())
    base = _set(_entry(PATH, active=_metadata("a"), pending=expired))
    head = _set(_entry(PATH, active=expired))

    issues = protected_base_transition_issues(
        base,
        head,
        changed_paths={PATH, "known-validation-gaps.yaml"},
        today=TODAY,
    )

    assert any("pending approval expired" in issue for issue in issues)


def test_fingerprint_is_semantic_deterministic_and_retains_duplicates():
    validate = {
        "passed": False,
        "duration_ms": 123,
        "validators": {
            "ci": {
                "passed": False,
                "issues": ["second /tmp/work", "first", "first"],
                "error": "first",
                "raw_output": "ignored",
            },
            "compile": {"passed": True, "issues": ["ignored"]},
        },
    }
    companion = {
        "present": True,
        "passed": False,
        "path": "/tmp/work/us/statutes/26/1.test.yaml",
        "cases": 2,
        "failures": [
            {"file": "/tmp/work/test", "case": "b", "message": "later"},
            {"file": "/tmp/work/test", "case": "a", "message": "earlier"},
        ],
        "compiled_programs": 999,
    }
    replacements = {"/tmp/work": "<repo>"}

    canonical = json.loads(
        canonicalize_outcome(validate, companion, replacements=replacements).decode(
            "utf-8"
        )
    )
    digest = fingerprint_outcome(validate, companion, replacements=replacements)

    assert canonical["schema"] == "rulespec-validation-failure/v1"
    assert canonical["validate"]["validators"] == {
        "ci": {
            "error": "first",
            "issues": ["first", "first", "second <repo>"],
        }
    }
    assert [failure["case"] for failure in canonical["companion"]["failures"]] == [
        "a",
        "b",
    ]
    assert "/tmp/work" not in json.dumps(canonical)
    assert digest == fingerprint_outcome(
        {**validate, "duration_ms": 999999},
        {**companion, "compiled_programs": 0},
        replacements=replacements,
    )
    assert digest != fingerprint_outcome(
        validate,
        {**companion, "cases": 3},
        replacements=replacements,
    )


def test_fingerprint_normalizes_validator_owned_alias_and_temp_directories():
    def validate(alias: str, temporary: str) -> dict:
        return {
            "passed": False,
            "validators": {
                "ci": {
                    "passed": False,
                    "error": (
                        f"compile {alias}/rulespec-us/us/statutes/1.yaml "
                        f"via {temporary}/compiled.json"
                    ),
                    "issues": [],
                }
            },
        }

    companion = {
        "present": False,
        "passed": True,
        "path": "us/statutes/1.test.yaml",
        "cases": 0,
        "failures": [],
    }
    first = validate(
        "/tmp/axiom-rulespec-repo-aliases/aaaaaaaaaaaaaaaa",
        "/tmp/tmpFirst123",
    )
    second = validate(
        "/tmp/axiom-rulespec-repo-aliases/bbbbbbbbbbbbbbbb",
        "/tmp/tmpSecond456",
    )

    assert fingerprint_outcome(
        first, companion, replacements={"/tmp": "<system-tmp>"}
    ) == fingerprint_outcome(second, companion, replacements={"/tmp": "<system-tmp>"})


def test_verifier_restate_allows_only_fingerprint_restates_and_removals():
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    other = "us/statutes/2.yaml"
    staged = "us/statutes/3.yaml"
    base = _set(
        _entry(PATH, active=_metadata("a")),
        _entry(other, active=_metadata("b")),
        _entry(staged, active=_metadata("c"), pending=_metadata("d")),
    )
    restated = _set(
        _entry(PATH, active=_metadata("e")),
        _entry(staged, active=_metadata("f"), pending=_metadata("d")),
    )
    assert verifier_restate_transition_issues(base, restated) == ()
    assert verifier_restate_transition_issues(base, base) == ()
    # The flag reaches the same check, and without it the restate is refused.
    assert (
        protected_base_transition_issues(
            base, restated, changed_paths={"x"}, today=TODAY, verifier_restate=True
        )
        == ()
    )
    assert any(
        "must exactly consume" in issue
        for issue in protected_base_transition_issues(
            base, restated, changed_paths={"x"}, today=TODAY
        )
    )


@pytest.mark.parametrize(
    ("head_entries", "expected"),
    [
        # A new entry.
        (
            lambda: (
                _entry(PATH, active=_metadata("a")),
                _entry("us/statutes/9.yaml", active=_metadata("a")),
            ),
            "cannot add a waiver entry",
        ),
        # A later expiry, another issue, another owner.
        (
            lambda: (_entry(PATH, active=_metadata("e", expires="2027-06-01")),),
            "may change only the fingerprint",
        ),
        (
            lambda: (
                _entry(
                    PATH,
                    active=_metadata(
                        "e",
                        issue="https://github.com/TheAxiomFoundation/rulespec-us/issues/1",
                    ),
                ),
            ),
            "may change only the fingerprint",
        ),
        (
            lambda: (_entry(PATH, active=_metadata("e", owner="@other")),),
            "may change only the fingerprint",
        ),
        # A new pending record beside the active one.
        (
            lambda: (_entry(PATH, active=_metadata("a"), pending=_metadata("e")),),
            "may change only the fingerprint",
        ),
        # The active record replaced by a pending one.
        (
            lambda: (_entry(PATH, pending=_metadata("a")),),
            "may change only the fingerprint",
        ),
    ],
)
def test_verifier_restate_refuses_every_other_change(head_entries, expected):
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    base = _set(_entry(PATH, active=_metadata("a")))
    issues = verifier_restate_transition_issues(base, _set(*head_entries()))
    assert len(issues) >= 1
    assert any(expected in issue for issue in issues), issues
    expected_check = {
        "cannot add a waiver entry": "new-entry",
        "may change only the fingerprint": "metadata-changed",
    }[expected]
    assert all(isinstance(issue, ValidationIssue) for issue in issues)
    assert {issue.check for issue in issues} == {
        f"validation-waivers:verifier-restate/{expected_check}"
    }
    assert all(issue.subject.module for issue in issues)


def test_verifier_restate_refuses_consumption_and_pending_changes():
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    staged = _set(_entry(PATH, active=_metadata("a"), pending=_metadata("b")))
    for head in (
        # Consumption is an ordinary transition, not a restate.
        _set(_entry(PATH, active=_metadata("b"))),
        # A changed or dropped pending record.
        _set(_entry(PATH, active=_metadata("a"), pending=_metadata("c"))),
        _set(_entry(PATH, active=_metadata("a"))),
    ):
        issues = verifier_restate_transition_issues(staged, head)
        assert any("may change only the fingerprint" in issue for issue in issues)
    # An entry with a pending record cannot be removed.
    pending_only = _set(_entry(PATH, pending=_metadata("b")))
    for base in (staged, pending_only):
        issues = verifier_restate_transition_issues(base, _set())
        assert any("can remove only an entry" in issue for issue in issues)
        assert all(isinstance(issue, ValidationIssue) for issue in issues)
        assert {issue.check for issue in issues} == {
            "validation-waivers:verifier-restate/invalid-removal"
        }
        assert all(issue.subject.module == PATH for issue in issues)


def test_verifier_restate_activates_an_exact_pending_only_record():
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    # An owner-approved pending record for a module that the earlier
    # verifier passes, activated by the switch to the verifier that fails it.
    base = _set(
        _entry(PATH, pending=_metadata("p")),
        _entry(OTHER_PATH, active=_metadata("a")),
    )
    head = _set(
        _entry(PATH, active=_metadata("p")),
        _entry(OTHER_PATH, active=_metadata("b")),
    )
    assert verifier_restate_transition_issues(base, head, today=TODAY) == ()
    assert (
        protected_base_transition_issues(
            base, head, changed_paths={"x"}, today=TODAY, verifier_restate=True
        )
        == ()
    )


@pytest.mark.parametrize(
    ("base_entries", "head_entries", "check"),
    [
        # A different fingerprint than the approved one.
        (
            lambda: (_entry(PATH, pending=_metadata("p")),),
            lambda: (_entry(PATH, active=_metadata("q")),),
            "metadata-changed",
        ),
        # Other owner, issue or expiry than the approval.
        (
            lambda: (_entry(PATH, pending=_metadata("p")),),
            lambda: (_entry(PATH, active=_metadata("p", owner="@other")),),
            "metadata-changed",
        ),
        (
            lambda: (_entry(PATH, pending=_metadata("p")),),
            lambda: (_entry(PATH, active=_metadata("p", expires="2026-09-01")),),
            "metadata-changed",
        ),
        # The record is kept after activation.
        (
            lambda: (_entry(PATH, pending=_metadata("p")),),
            lambda: (_entry(PATH, active=_metadata("p"), pending=_metadata("p")),),
            "metadata-changed",
        ),
        # The pending record changed instead of activated.
        (
            lambda: (_entry(PATH, pending=_metadata("p")),),
            lambda: (_entry(PATH, pending=_metadata("q")),),
            "metadata-changed",
        ),
        # The record is absent on the base and present on the head.
        (
            lambda: (),
            lambda: (_entry(PATH, active=_metadata("p")),),
            "new-entry",
        ),
        # The approval names another path.
        (
            lambda: (_entry(OTHER_PATH, pending=_metadata("p")),),
            lambda: (
                _entry(OTHER_PATH, pending=_metadata("p")),
                _entry(PATH, active=_metadata("p")),
            ),
            "new-entry",
        ),
        # The approval expired.
        (
            lambda: (_entry(PATH, pending=_metadata("p", expires="2026-07-10")),),
            lambda: (_entry(PATH, active=_metadata("p", expires="2026-07-10")),),
            "expired-approval",
        ),
        # Beside an active record, consumption stays an ordinary transition.
        (
            lambda: (_entry(PATH, active=_metadata("a"), pending=_metadata("p")),),
            lambda: (_entry(PATH, active=_metadata("p")),),
            "metadata-changed",
        ),
    ],
)
def test_verifier_restate_refuses_any_other_activation(
    base_entries, head_entries, check
):
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    issues = verifier_restate_transition_issues(
        _set(*base_entries()), _set(*head_entries()), today=TODAY
    )
    assert len(issues) == 1, issues
    assert issues[0].check == f"validation-waivers:verifier-restate/{check}"
    assert issues[0].subject.module == PATH


def test_verifier_restate_activation_does_not_cover_other_metadata_changes():
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    base = _set(
        _entry(PATH, pending=_metadata("p")),
        _entry(OTHER_PATH, active=_metadata("a")),
    )
    for changed in (
        _metadata("a", owner="@other"),
        _metadata(
            "a", issue="https://github.com/TheAxiomFoundation/rulespec-us/issues/1"
        ),
        _metadata("a", expires="2026-09-01"),
    ):
        head = _set(
            _entry(PATH, active=_metadata("p")),
            _entry(OTHER_PATH, active=changed),
        )
        issues = verifier_restate_transition_issues(base, head, today=TODAY)
        assert [issue.subject.module for issue in issues] == [OTHER_PATH], issues
        assert issues[0].check == "validation-waivers:verifier-restate/metadata-changed"


def test_verifier_restate_refuses_an_approval_that_expired_after_it_landed():
    from axiom_encode.validation_waivers import verifier_restate_transition_issues

    # Valid on the day it landed, expired on the day of the switch.
    approval = _metadata("p", expires=(TODAY + timedelta(days=1)).isoformat())
    base = _set(_entry(PATH, pending=approval))
    head = _set(_entry(PATH, active=approval))
    assert verifier_restate_transition_issues(base, head, today=TODAY) == ()
    for later in (TODAY + timedelta(days=1), TODAY + timedelta(days=30)):
        issues = verifier_restate_transition_issues(base, head, today=later)
        assert [issue.check for issue in issues] == [
            "validation-waivers:verifier-restate/expired-approval"
        ]


def test_a_ledger_with_two_records_for_one_path_does_not_load(tmp_path):
    root = tmp_path / "rulespec-us"
    (root / "us/statutes/26").mkdir(parents=True)
    (root / PATH).write_text("format: rulespec/v1\n")
    ledger = root / "known-validation-gaps.yaml"
    record = (
        "    pending:\n"
        f'      fingerprint: "sha256:{"p" * 64}"\n'
        '      owner: "@owner"\n'
        '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
        f'      expires: "{EXPIRY}"\n'
    )
    ledger.write_text(f'validate_failures:\n  "{PATH}":\n{record}  "{PATH}":\n{record}')
    with pytest.raises(WaiverSchemaError):
        load_validation_waivers(ledger, repo_root=root, today=TODAY)


def _repin_ledger(active: str | None, pending: str | None) -> ValidationWaiverSet:
    if active is None and pending is None:
        return _set()
    return _set(
        _entry(
            PATH,
            active=_metadata(active) if active else None,
            pending=_metadata(pending) if pending else None,
        )
    )


@pytest.mark.parametrize(
    ("base_state", "head_state"),
    [
        pytest.param(("a", None), ("a", None), id="unchanged-active-only"),
        pytest.param((None, "b"), (None, "b"), id="unchanged-pending-only"),
        pytest.param(("a", "b"), ("a", "b"), id="unchanged-active-and-pending"),
        pytest.param(("a", "b"), ("b", None), id="consume-active-and-pending"),
        pytest.param((None, "b"), ("b", None), id="consume-pending-only"),
        pytest.param(("a", None), (None, None), id="retire-active-only"),
    ],
)
def test_corpus_release_repin_accepts_exact_transitions(base_state, head_state):
    assert (
        corpus_release_repin_transition_issues(
            _repin_ledger(*base_state), _repin_ledger(*head_state)
        )
        == ()
    )


@pytest.mark.parametrize(
    ("base_state", "head_state", "check"),
    [
        pytest.param((None, None), ("a", None), "new-entry", id="new-entry"),
        pytest.param(
            ("a", None),
            ("b", None),
            "invalid-consumption",
            id="replace-active-without-pending",
        ),
        pytest.param(
            ("a", None),
            ("a", "b"),
            "invalid-consumption",
            id="stage-pending",
        ),
        pytest.param(
            ("a", "b"),
            ("b", "b"),
            "invalid-consumption",
            id="activate-and-keep-pending",
        ),
        pytest.param(
            ("a", "b"),
            ("a", None),
            "invalid-consumption",
            id="drop-pending-without-consumption",
        ),
        pytest.param(
            ("a", "b"), (None, None), "invalid-removal", id="remove-active-and-pending"
        ),
        pytest.param(
            (None, "b"), (None, None), "invalid-removal", id="remove-pending-only"
        ),
        pytest.param(
            (None, "b"), (None, "c"), "invalid-consumption", id="replace-pending-only"
        ),
        pytest.param(
            (None, "b"),
            ("b", "b"),
            "invalid-consumption",
            id="activate-pending-only-and-keep-pending",
        ),
    ],
)
def test_corpus_release_repin_refuses_other_entry_transitions(
    base_state, head_state, check
):
    (issue,) = corpus_release_repin_transition_issues(
        _repin_ledger(*base_state), _repin_ledger(*head_state)
    )
    assert isinstance(issue, ValidationIssue)
    assert issue.check == f"validation-waivers:corpus-release-repin/{check}"
    assert issue.subject.module == PATH


@pytest.mark.parametrize(
    "changed_field",
    [
        {"fingerprint": f"sha256:{'c' * 64}"},
        {"owner": "@other"},
        {"issue": "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"},
        {"expires": (date.fromisoformat(EXPIRY) - timedelta(days=1)).isoformat()},
    ],
    ids=["fingerprint", "owner", "issue", "expiry"],
)
def test_corpus_release_repin_refuses_changed_approval_fields(changed_field):
    pending = _metadata("b")
    base = _set(_entry(PATH, active=_metadata("a"), pending=pending))
    head = _set(_entry(PATH, active=replace(pending, **changed_field)))

    (issue,) = corpus_release_repin_transition_issues(base, head)
    assert isinstance(issue, ValidationIssue)
    assert issue.check == "validation-waivers:corpus-release-repin/invalid-consumption"
    assert issue.subject.module == PATH


_repin_records = st.sampled_from(
    tuple(
        _metadata(fingerprint, owner=owner)
        for fingerprint in ("a", "b")
        for owner in ("@MaxGhenis", "@other")
    )
)
_repin_entries = st.one_of(
    st.tuples(_repin_records, st.none()),
    st.tuples(st.none(), _repin_records),
    st.tuples(_repin_records, _repin_records),
)
_repin_ledgers = st.dictionaries(
    st.sampled_from((PATH, OTHER_PATH, "us/regulations/7-cfr/273/24.yaml")),
    _repin_entries,
)


@given(base=_repin_ledgers, head=_repin_ledgers)
@settings(
    database=None,
    deadline=None,
    suppress_health_check=(HealthCheck.too_slow,),
)
def test_corpus_release_repin_accepts_only_allowed_ledger_shapes(base, head):
    # Form the per-path menu of allowed successor states from the base alone.
    allowed = {
        path: {(active, pending), (pending, None) if pending else None}
        for path, (active, pending) in base.items()
    }
    expected = head.keys() <= base.keys() and all(
        head.get(path) in states for path, states in allowed.items()
    )

    def ledger(entries):
        return _set(
            *(
                _entry(path, active=active, pending=pending)
                for path, (active, pending) in entries.items()
            )
        )

    issues = corpus_release_repin_transition_issues(ledger(base), ledger(head))
    assert (issues == ()) is expected


def _repin_toolchain(ledger: bytes, *, release: str, content_marker: str) -> bytes:
    return (
        "[toolchain]\n"
        f'axiom_corpus_release = "{release}"\n'
        f'axiom_corpus_release_content_sha256 = "{content_marker * 64}"\n'
        f'validation_waiver_set_sha256 = "{hashlib.sha256(ledger).hexdigest()}"\n'
    ).encode()


@pytest.fixture
def repin_blobs():
    base = _valid_yaml(active=False, pending=True).encode()
    head = base.replace(b"pending:", b"active:")
    return (
        _repin_toolchain(base, release="base-release", content_marker="0"),
        _repin_toolchain(head, release="head-release", content_marker="1"),
        base,
        head,
    )


@pytest.mark.parametrize(
    ("release", "content_marker"),
    [
        pytest.param("head-release", "0", id="name-only"),
        pytest.param("base-release", "1", id="content-sha-only"),
    ],
)
def test_corpus_release_repin_byte_predicate_accepts_either_identity_change(
    repin_blobs, release, content_marker
):
    base_toolchain, _, base, head = repin_blobs
    head_toolchain = _repin_toolchain(
        head, release=release, content_marker=content_marker
    )
    assert (
        corpus_release_repin_ledger_change_issues(
            base_toolchain, head_toolchain, base, head, today=TODAY
        )
        == ()
    )


@pytest.mark.parametrize(
    ("blob_index", "value", "check"),
    [
        pytest.param(0, b"[toolchain", "release-not-moved", id="malformed-base-toml"),
        pytest.param(1, b"\xff", "release-not-moved", id="non-utf8-head-toml"),
        pytest.param(
            0,
            b"[toolchain]\nextra = " + b"[" * 1500 + b"0" + b"]" * 1500,
            "release-not-moved",
            id="too-deep-base-toml",
        ),
        pytest.param(
            2, b"validate_failures: []", "invalid-ledger", id="bad-base-ledger"
        ),
        pytest.param(
            3, b"validate_failures: []", "invalid-ledger", id="bad-head-ledger"
        ),
        pytest.param(
            3, _valid_yaml().encode(), "invalid-consumption", id="inexact-consumption"
        ),
    ],
)
def test_corpus_release_repin_byte_predicate_refuses_invalid_input(
    repin_blobs, blob_index, value, check
):
    blobs = list(repin_blobs)
    blobs[blob_index] = value
    (issue,) = corpus_release_repin_ledger_change_issues(*blobs, today=TODAY)
    assert isinstance(issue, ValidationIssue)
    assert issue.check == f"validation-waivers:corpus-release-repin/{check}"


def test_corpus_release_repin_byte_predicate_requires_release_to_move(repin_blobs):
    base_toolchain, _, base, head = repin_blobs
    head_toolchain = _repin_toolchain(head, release="base-release", content_marker="0")
    assert head_toolchain != base_toolchain

    (issue,) = corpus_release_repin_ledger_change_issues(
        base_toolchain, head_toolchain, base, head, today=TODAY
    )
    assert isinstance(issue, ValidationIssue)
    assert issue.check == "validation-waivers:corpus-release-repin/release-not-moved"
