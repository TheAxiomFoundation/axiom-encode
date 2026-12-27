"""The inactive split scope of a reviewed replacement.

Synthetic bytes only. The paths copy the shape of a real case on rulespec-us
main (``us/regulations/7-cfr/273/4.yaml`` and three of its paragraphs), not
its content.
"""

import hashlib
import inspect
from pathlib import Path

import pytest

from axiom_encode import reviewed_replacement_admission as rra
from axiom_encode import reviewed_replacement_split as split
from axiom_encode.checks import ValidationIssue, load_checks
from axiom_encode.reviewed_pr_admission import INDEX_PATH
from axiom_encode.reviewed_replacement_admission import ReplacementSelector
from axiom_encode.reviewed_replacement_split import (
    CHECK_SPLIT_SCOPE,
    MAX_SPLIT_UNITS,
    SCOPE_SCHEMA,
    SWITCHED_OFF,
    SplitScopeError,
    split_scope,
)

HEAD = "a" * 40
OLD = "us/regulations/7-cfr/273/4.yaml"
OLD_TEST = "us/regulations/7-cfr/273/4.test.yaml"
CHILDREN = (
    "us/regulations/7-cfr/273/4/a/6/iii.yaml",
    "us/regulations/7-cfr/273/4/a/6/iv.yaml",
    "us/regulations/7-cfr/273/4/c/6.yaml",
)
IMPORTER = "us-ny/regulations/18-nycrr/387/9/a/2.yaml"
IMPORTER_TEST = "us/policies/usda/snap/state-plan-composition.test.yaml"
IMPORTER_TEST_MODULE = "us/policies/usda/snap/state-plan-composition.yaml"
PROGRAM = "programs/us-az/snap/fy-2026.yaml"
OLD_OWNER = ".axiom/encoding-manifests/us/regulations/7-cfr/273/4.json"
LEDGER = "known-validation-gaps.yaml"
SELECTOR = ReplacementSelector(
    "us", 7, HEAD, "us/regulation/7/273/4", OLD, "codex/split-273-4"
)


def companion(path: str) -> str:
    return path.removesuffix(".yaml") + ".test.yaml"


def blob_id(raw: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()


def base_files() -> dict[str, bytes]:
    return {
        OLD: b"old module\n",
        OLD_TEST: b"old tests\n",
        IMPORTER: b"imports us:regulations/7-cfr/273/4\n",
        IMPORTER_TEST: b"reads us:regulations/7-cfr/273/4#input.x\n",
        IMPORTER_TEST_MODULE: b"composition\n",
        PROGRAM: b"scope: regulations/7-cfr/273/4\n",
        OLD_OWNER: b"{}\n",
        LEDGER: b"entries: {}\n",
        "README.md": b"readme\n",
        "us/regulations/7-cfr/273/5.yaml": b"another section\n",
        "us/regulations/7-cfr/273/5.test.yaml": b"another section tests\n",
    }


def head_files() -> dict[str, bytes]:
    files = base_files()
    del files[OLD], files[OLD_TEST]
    for path in CHILDREN:
        files[path] = f"new module {path}\n".encode()
        files[companion(path)] = f"new tests {path}\n".encode()
    files[IMPORTER] = b"imports us:regulations/7-cfr/273/4/a/6/iii\n"
    files[IMPORTER_TEST] = b"reads us:regulations/7-cfr/273/4/a/6/iii#input.x\n"
    files[PROGRAM] = b"scope: regulations/7-cfr/273/4/a/6/iii\n"
    return files


def tree(files: dict[str, bytes], modes: dict[str, str] | None = None) -> dict:
    directories = set()
    for path in files:
        parts = path.split("/")[:-1]
        directories.update("/".join(parts[: end + 1]) for end in range(len(parts)))
    entries = [
        {"path": path, "type": "tree", "mode": "040000", "sha": "f" * 40}
        for path in sorted(directories)
    ]
    entries += [
        {
            "path": path,
            "type": "blob",
            "mode": (modes or {}).get(path, "100644"),
            "sha": blob_id(raw),
        }
        for path, raw in sorted(files.items())
    ]
    return {"truncated": False, "tree": entries}


def delta(base: dict[str, bytes], head: dict[str, bytes]) -> list[dict]:
    changed = []
    for path in sorted(base.keys() | head.keys()):
        if base.get(path) == head.get(path):
            continue
        status = (
            "added"
            if path not in base
            else "removed"
            if path not in head
            else "modified"
        )
        changed.append({"filename": path, "status": status})
    return changed


class Case:
    """One candidate: both trees and the change set GitHub would show."""

    def __init__(self, base=None, head=None, modes=None):
        self.base = base_files() if base is None else base
        self.head = head_files() if head is None else head
        self.modes = modes
        self.files: list[dict] | None = None
        self.base_tree: dict | None = None
        self.head_tree: dict | None = None

    def run(self, selector=SELECTOR):
        files = delta(self.base, self.head) if self.files is None else self.files
        return split_scope(
            selector,
            [dict(item) for item in files],
            self.base_tree or tree(self.base),
            self.head_tree or tree(self.head, self.modes),
            {"files": [dict(item) for item in files]},
        )


@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(split, "REPLACEMENT_SPLIT_ENABLED", True)
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", True)


def refused(case: Case, match: str, selector=SELECTOR) -> SplitScopeError:
    with pytest.raises(SplitScopeError, match=match) as caught:
        case.run(selector)
    error = caught.value
    assert error.issues
    for issue in error.issues:
        assert isinstance(issue, ValidationIssue)
        assert issue.check == CHECK_SPLIT_SCOPE.id
    return error


# --- The switch ----------------------------------------------------------------


def test_the_switch_is_off_and_pinned():
    """The one pin of the shipped value. Turning it on changes it here."""
    source = Path(split.__file__).read_text()
    assert split.REPLACEMENT_SPLIT_ENABLED is False
    assert "\nREPLACEMENT_SPLIT_ENABLED: Final[bool] = False\n" in source
    assert "os.environ" not in source and "getenv" not in source
    assert split.switch_on() is False and split.enabled() is False


class _Unreadable:
    """Any read of an argument fails the test."""

    def __getattr__(self, name):
        raise AssertionError(f"read {name} while switched off")

    def __iter__(self):
        raise AssertionError("iterated while switched off")

    def __getitem__(self, key):
        raise AssertionError("indexed while switched off")


@pytest.mark.parametrize(
    "own,lane",
    [
        (False, True),
        (True, False),
        (False, False),
        (1, True),
        ("True", True),
        (None, True),
        (True, 1),
        (True, "True"),
        (True, None),
    ],
)
def test_either_switch_not_exactly_true_refuses_without_reading(monkeypatch, own, lane):
    monkeypatch.setattr(split, "REPLACEMENT_SPLIT_ENABLED", own)
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", lane)
    unreadable = _Unreadable()
    with pytest.raises(SplitScopeError, match=SWITCHED_OFF) as caught:
        split_scope(unreadable, unreadable, unreadable, unreadable, unreadable)
    assert [issue.check for issue in caught.value.issues] == [CHECK_SPLIT_SCOPE.id]
    assert split.enabled() is False


def test_shipped_switches_refuse_a_valid_split():
    with pytest.raises(SplitScopeError, match=SWITCHED_OFF):
        Case().run()


def test_the_lane_switch_is_read_only_after_the_own_switch():
    """Switched off, this module does not import the admission module."""
    source = Path(split.__file__).read_text()
    module_level = [
        line for line in source.splitlines() if line.startswith(("import ", "from "))
    ]
    assert not any("reviewed_replacement" in line for line in module_level)
    assert not any("reviewed_pr_admission" in line for line in module_level)
    enabled = inspect.getsource(split.enabled)
    assert enabled.index("if not switch_on():") < enabled.index(
        "reviewed_replacement_admission"
    )
    scope = inspect.getsource(split.split_scope)
    body = scope.split('"""', 2)[2]
    assert body.lstrip().startswith("_require_enabled()")


def test_nothing_imports_the_module():
    root = Path(split.__file__).resolve().parents[2]
    for path in [*(root / "src").rglob("*.py"), *(root / "scripts").rglob("*.py")]:
        if path.name == "reviewed_replacement_split.py":
            continue
        text = path.read_text()
        if path.name in (
            "reviewed_replacement_split_content.py",
            "reviewed_replacement_split_value.py",
        ):
            # The inactive content slices. Each of their public entry points
            # refuses first unless ``enabled()`` here is true
            # (tests/test_reviewed_replacement_split_content.py).
            continue
        # The names of the content modules contain this module's name.
        text = text.replace("reviewed_replacement_split_content", "")
        text = text.replace("reviewed_replacement_split_value", "")
        if path == root / "src" / "axiom_encode" / "checks.py":
            # The check registry loads every module that declares a check.
            assert text.count("reviewed_replacement_split") == 1
            assert '    "axiom_encode.reviewed_replacement_split",\n' in text
            continue
        assert "reviewed_replacement_split" not in text, path
    for path in (root / ".github" / "workflows").glob("*.y*ml"):
        assert "reviewed_replacement_split" not in path.read_text(), path


def test_the_check_is_declared_and_staged():
    from axiom_encode.harness.encodebench_stages import stage_for_check

    check = load_checks()[CHECK_SPLIT_SCOPE.id]
    assert check.gate == "manifest"
    assert stage_for_check(check.id, gate=check.gate) == "out_of_encoder"


def test_the_document_states_the_switch():
    text = (
        Path(__file__).resolve().parents[1] / "docs/local-reviewed-replacements.md"
    ).read_text()
    section = text.split("## Split scope (inactive)")[1].split("\n## ")[0]
    assert ("**Switched off.**" in section) is (
        split.REPLACEMENT_SPLIT_ENABLED is False
    )
    assert "`REPLACEMENT_SPLIT_ENABLED = False`" in section
    assert SCOPE_SCHEMA in section
    assert CHECK_SPLIT_SCOPE.id in section


# --- A valid split ---------------------------------------------------------------


def test_valid_split_is_named_exactly(on):
    scope = Case().run()
    assert scope.replaced == OLD
    assert scope.replaced_companion == OLD_TEST
    assert scope.added == CHILDREN
    assert scope.dependents == (
        (PROGRAM, split.DEPENDENT_PROGRAM),
        (IMPORTER, split.DEPENDENT_MODULE),
        (IMPORTER_TEST, split.DEPENDENT_COMPANION),
    )
    assert scope.index_changed is False
    assert scope.record() == {
        "added": [{"companion": companion(p), "path": p} for p in CHILDREN],
        "authorizes_signing": False,
        "dependents": [
            {"kind": "program", "path": PROGRAM, "proven": False},
            {"kind": "module", "path": IMPORTER, "proven": False},
            {"kind": "companion", "path": IMPORTER_TEST, "proven": False},
        ],
        "index_changed": False,
        "replaced": {"companion": OLD_TEST, "path": OLD},
        "schema": SCOPE_SCHEMA,
    }


def test_a_module_that_stays_under_the_prefix_without_nesting_is_admitted(on):
    """Only an ancestor or a descendant of a new module refuses, not a sibling."""
    case = Case()
    _keep("us/regulations/7-cfr/273/4/a/6/ii.yaml")(case)
    _keep("us/regulations/7-cfr/273/4/b.yaml")(case)
    assert case.run().added == tuple(sorted(CHILDREN))


def test_new_modules_that_nest_in_each_other_are_refused(on):
    """An outer new module would state the text of an inner one again."""
    case = Case()
    _add_pair("us/regulations/7-cfr/273/4/a/6.yaml")(case)
    refused(
        case,
        "candidate PR adds us/regulations/7-cfr/273/4/a/6.yaml and "
        "us/regulations/7-cfr/273/4/a/6/iii.yaml, which nests in it",
    )


def test_new_modules_side_by_side_are_not_nested(on):
    case = Case()
    _add_pair("us/regulations/7-cfr/273/4/a/7.yaml")(case)
    assert "us/regulations/7-cfr/273/4/a/7.yaml" in case.run().added


def test_a_companion_dependent_needs_a_regular_module_on_main(on):
    case = Case()
    case.base_tree = tree(case.base, {IMPORTER_TEST_MODULE: "120000"})
    refused(case, f"{IMPORTER_TEST}, whose module is not a regular 100644 blob")


def test_split_without_dependents_and_without_an_old_companion(on):
    case = Case()
    del case.base[OLD_TEST]
    for path in (IMPORTER, IMPORTER_TEST, PROGRAM):
        case.head[path] = case.base[path]
    scope = case.run()
    assert scope.replaced_companion is None
    assert scope.dependents == ()
    assert scope.record()["replaced"] == {"companion": None, "path": OLD}


@pytest.mark.parametrize("on_base", [False, True])
def test_the_derived_index_may_change(on, on_base):
    case = Case()
    if on_base:
        case.base[INDEX_PATH] = b"{}\n"
    case.head[INDEX_PATH] = b'{"new": 1}\n'
    assert case.run().index_changed is True


def test_one_new_module_is_enough_and_the_bound_is_inclusive(on):
    case = Case()
    for path in CHILDREN[1:]:
        del case.head[path], case.head[companion(path)]
    assert case.run().added == CHILDREN[:1]
    case = Case()
    for path in CHILDREN:
        del case.head[path], case.head[companion(path)]
    for index in range(MAX_SPLIT_UNITS):
        path = f"us/regulations/7-cfr/273/4/p/{index}.yaml"
        case.head[path] = b"m%d\n" % index
        case.head[companion(path)] = b"t%d\n" % index
    assert len(case.run().added) == MAX_SPLIT_UNITS


# --- Known-bad change sets --------------------------------------------------------


def _keep_old_companion(case):
    case.head[OLD_TEST] = case.base[OLD_TEST]


def _modify_old_companion(case):
    case.head[OLD_TEST] = b"edited old tests\n"


def _keep_old_primary_modified(case):
    case.head[OLD] = b"thin parent\n"


def _keep_old_primary_unchanged(case):
    case.head[OLD] = case.base[OLD]


def _no_new_module(case):
    for path in CHILDREN:
        del case.head[path], case.head[companion(path)]


def _add_sibling_section_child(case):
    case.head["us/regulations/7-cfr/273/5/a.yaml"] = b"m\n"
    case.head["us/regulations/7-cfr/273/5/a.test.yaml"] = b"t\n"


def _add_prefix_lookalike(case):
    case.head["us/regulations/7-cfr/273/40.yaml"] = b"m\n"
    case.head["us/regulations/7-cfr/273/40.test.yaml"] = b"t\n"


def _add_other_jurisdiction(case):
    case.head["us-az/regulations/7-cfr/273/4/a.yaml"] = b"m\n"
    case.head["us-az/regulations/7-cfr/273/4/a.test.yaml"] = b"t\n"


def _add_module_without_companion(case):
    del case.head[companion(CHILDREN[0])]


def _add_companion_without_module(case):
    del case.head[CHILDREN[0]]


def _add_non_yaml_under_prefix(case):
    case.head["us/regulations/7-cfr/273/4/notes.md"] = b"notes\n"


def _remove_another_module(case):
    del case.head["us/regulations/7-cfr/273/5.yaml"]


def _remove_another_companion(case):
    del case.head["us/regulations/7-cfr/273/5.test.yaml"]


def _add_manifest(case):
    case.head[".axiom/encoding-manifests/us/regulations/7-cfr/273/4/c/6.json"] = b"{}\n"


def _delete_old_owner(case):
    del case.head[OLD_OWNER]


def _add_folded_axiom(case):
    case.head["us/.AXIOM/x.json"] = b"{}\n"


def _modify_ledger(case):
    case.head[LEDGER] = b"entries: {changed: 1}\n"


def _modify_readme(case):
    case.head["README.md"] = b"changed\n"


def _modify_workflow(case):
    case.base[".github/workflows/ci.yml"] = b"on: push\n"
    case.head[".github/workflows/ci.yml"] = b"on: pull_request_target\n"


def _modify_program_test(case):
    case.base["programs/us-az/snap/fy-2026.test.yaml"] = b"a\n"
    case.head["programs/us-az/snap/fy-2026.test.yaml"] = b"b\n"


def _modify_non_yaml_in_jurisdiction(case):
    case.base["us/notes.txt"] = b"a\n"
    case.head["us/notes.txt"] = b"b\n"


def _modify_yaml_outside_a_jurisdiction(case):
    case.base["tools/config.yaml"] = b"a\n"
    case.head["tools/config.yaml"] = b"b\n"


def _modify_yaml_workflow(case):
    case.base[".github/workflows/ci.yaml"] = b"on: push\n"
    case.head[".github/workflows/ci.yaml"] = b"on: pull_request_target\n"


def _modify_top_level_yaml(case):
    case.base["oracle-coverage-pending.yaml"] = b"a\n"
    case.head["oracle-coverage-pending.yaml"] = b"b\n"


def _modify(path):
    def mutate(case):
        case.base[path] = b"a\n"
        case.head[path] = b"b\n"

    return mutate


def _add_pair(path):
    def mutate(case):
        case.head[path] = b"m\n"
        case.head[companion(path)] = b"t\n"

    return mutate


def _add_companion_chain(case):
    case.head["us/regulations/7-cfr/273/4/a/6/iii.test.test.yaml"] = b"x\n"
    case.head["us/regulations/7-cfr/273/4/a/6/iii.test.test.test.yaml"] = b"y\n"


def _add_dependent(case):
    case.head["us-ny/regulations/18-nycrr/387/9/a/3.yaml"] = b"m\n"


def _keep(path):
    def mutate(case):
        case.base[path] = b"stays\n"
        case.head[path] = b"stays\n"
        case.base[companion(path)] = b"stays t\n"
        case.head[companion(path)] = b"stays t\n"

    return mutate


def _remove_index(case):
    case.base[INDEX_PATH] = b"{}\n"
    case.head.pop(INDEX_PATH, None)


def _old_primary_not_on_main(case):
    del case.base[OLD]


def _old_companion_added_at_head(case):
    del case.base[OLD_TEST]
    case.head[OLD_TEST] = b"new tests at the old path\n"


def _too_many(case):
    for index in range(MAX_SPLIT_UNITS - len(CHILDREN) + 1):
        path = f"us/regulations/7-cfr/273/4/p/{index}.yaml"
        case.head[path] = b"m%d\n" % index
        case.head[companion(path)] = b"t%d\n" % index


def _non_ascii_path(case):
    case.head["us/regulations/7-cfr/273/4/é.yaml"] = b"m\n"
    case.head["us/regulations/7-cfr/273/4/é.test.yaml"] = b"t\n"


def _trailing_dot_segment(case):
    case.head["us/regulations/7-cfr/273/4/a./1.yaml"] = b"m\n"
    case.head["us/regulations/7-cfr/273/4/a./1.test.yaml"] = b"t\n"


def _case_alias_of_a_new_module(case):
    case.base["us/regulations/7-cfr/273/4/A/readme.yaml"] = b"x\n"
    case.head["us/regulations/7-cfr/273/4/A/readme.yaml"] = b"x\n"


KNOWN_BAD = {
    "old-companion-kept": (_keep_old_companion, "but not its companion"),
    "old-companion-modified": (_modify_old_companion, "but not its companion"),
    "thin-parent": (_keep_old_primary_modified, "replaced in place, not split"),
    "old-primary-unchanged": (_keep_old_primary_unchanged, "does not remove"),
    "deletion-only": (_no_new_module, "is a deletion, not a split"),
    "sibling-section-child": (_add_sibling_section_child, "273/5/a.yaml, which is not"),
    "prefix-lookalike": (_add_prefix_lookalike, "273/40.yaml, which is not"),
    "other-jurisdiction": (_add_other_jurisdiction, "us-az/.*which is not"),
    "module-without-companion": (
        _add_module_without_companion,
        "without its companion",
    ),
    "companion-without-module": (_add_companion_without_module, "without its module"),
    "non-yaml-under-prefix": (_add_non_yaml_under_prefix, "notes.md, which is not"),
    "second-module-removed": (_remove_another_module, "removes us/.*273/5.yaml"),
    "second-companion-removed": (
        _remove_another_companion,
        "removes us/.*273/5.test.yaml",
    ),
    "manifest-added": (_add_manifest, "written by the signing run"),
    "old-owner-deleted": (_delete_old_owner, "written by the signing run"),
    "folded-axiom": (_add_folded_axiom, "written by the signing run"),
    "ledger-modified": (_modify_ledger, "known-validation-gaps.yaml, which is not"),
    "readme-modified": (_modify_readme, "README.md, which is not"),
    "workflow-modified": (_modify_workflow, "ci.yml, which is not"),
    "program-test-modified": (_modify_program_test, "fy-2026.test.yaml, which is not"),
    "non-yaml-modified": (_modify_non_yaml_in_jurisdiction, "notes.txt, which is not"),
    "yaml-outside-jurisdiction": (
        _modify_yaml_outside_a_jurisdiction,
        "tools/config.yaml, which is not",
    ),
    "yaml-workflow": (_modify_yaml_workflow, "ci.yaml, which is not"),
    "top-level-yaml": (
        _modify_top_level_yaml,
        "oracle-coverage-pending.yaml, which is not",
    ),
    "dependent-two-letter-directory": (
        _modify("ci/deploy/x.yaml"),
        "ci/deploy/x.yaml, which is not",
    ),
    "dependent-other-country": (
        _modify("uk/statutes/x.yaml"),
        "uk/statutes/x.yaml, which is not",
    ),
    "dependent-two-parts": (
        _modify("us/sources.yaml"),
        "us/sources.yaml, which is not",
    ),
    "dependent-dot-directory": (
        _modify("us/.github/workflows/x.yaml"),
        "workflows/x.yaml, which is not",
    ),
    "dependent-companion-of-no-module": (
        _modify("us/sources.test.yaml"),
        "us/sources.test.yaml, which is not",
    ),
    "program-in-dot-directory": (
        _modify("programs/.hidden/x.yaml"),
        ".hidden/x.yaml, which is not",
    ),
    "dependent-not-a-jurisdiction": (
        _modify("us-/statutes/x.yaml"),
        "us-/statutes/x.yaml, which is not",
    ),
    "program-directory-non-yaml": (
        _modify("programs/us-az/snap/notes.txt"),
        "notes.txt, which is not",
    ),
    "dependent-outside-a-module-root": (
        _modify("us/config/known-validation-gaps.yaml"),
        "us/config/known-validation-gaps.yaml, which is not",
    ),
    "dependent-companion-outside-a-module-root": (
        _modify("us/config/x.test.yaml"),
        "us/config/x.test.yaml, which is not",
    ),
    "dependent-companion-without-its-module-on-main": (
        _modify("us/regulations/z/orphan.test.yaml"),
        "orphan.test.yaml, whose module is not a regular",
    ),
    "new-module-nests-in-a-staying-module": (
        _keep("us/regulations/7-cfr/273/4/a.yaml"),
        "4/a/6/iii.yaml, which nests in or contains the module "
        "us/regulations/7-cfr/273/4/a.yaml",
    ),
    "new-module-nests-in-a-staying-intermediate-module": (
        _keep("us/regulations/7-cfr/273/4/a/6.yaml"),
        "4/a/6/iv.yaml, which nests in or contains the module "
        "us/regulations/7-cfr/273/4/a/6.yaml",
    ),
    "new-module-contains-a-staying-module": (
        _keep("us/regulations/7-cfr/273/4/c/6/i.yaml"),
        "4/c/6.yaml, which nests in or contains the module "
        "us/regulations/7-cfr/273/4/c/6/i.yaml",
    ),
    "companion-chain": (_add_companion_chain, "without its module"),
    "child-with-empty-stem": (
        _add_pair("us/regulations/7-cfr/273/4/.yaml"),
        "which is not a module path",
    ),
    "child-in-dot-directory": (
        _add_pair("us/regulations/7-cfr/273/4/.x/a.yaml"),
        "which is not a module path",
    ),
    "dependent-added": (_add_dependent, "387/9/a/3.yaml, which is not"),
    "index-removed": (_remove_index, "removes .axiom/index"),
    "old-primary-not-on-main": (_old_primary_not_on_main, "not a regular 100644 blob"),
    "old-companion-added": (_old_companion_added_at_head, "which is not on main"),
    "too-many-units": (_too_many, f"at most {MAX_SPLIT_UNITS}"),
    "non-ascii-path": (_non_ascii_path, "not a plain ASCII path"),
    "trailing-dot-segment": (_trailing_dot_segment, "not a plain ASCII path"),
    "case-alias": (_case_alias_of_a_new_module, "collides with"),
}


@pytest.mark.parametrize("name", sorted(KNOWN_BAD))
def test_known_bad_change_set_is_refused(on, name):
    mutate, match = KNOWN_BAD[name]
    case = Case()
    mutate(case)
    refused(case, match)


@pytest.mark.parametrize("layout", [0, 1, 2])
def test_new_module_with_an_owner_on_main_is_refused(on, layout):
    owner = rra._owner_manifest_candidates(CHILDREN[2])[layout]
    case = Case()
    case.base[owner] = b"{}\n"
    case.head[owner] = b"{}\n"
    error = refused(case, "already has the owner manifest")
    assert [issue.subject.module for issue in error.issues] == [CHILDREN[2]]


def test_owner_path_alias_of_a_new_module_is_refused(on):
    owner = rra._owner_manifest_candidates(CHILDREN[2])[0]
    alias = owner.replace("/c/6.json", "/C/6.json")
    case = Case()
    case.base[alias] = b"{}\n"
    case.head[alias] = b"{}\n"
    refused(case, "collides with")


@pytest.mark.parametrize("status", ["renamed", "copied", "changed", "unchanged", None])
def test_any_other_status_is_refused(on, status):
    case = Case()
    case.files = delta(case.base, case.head)
    case.files[-1]["status"] = status
    refused(case, "renames nothing")


def test_duplicate_or_malformed_file_entry_is_refused(on):
    case = Case()
    case.files = delta(case.base, case.head)
    case.files.append(dict(case.files[0]))
    refused(case, "invalid or duplicate changed file")
    case.files = [{"status": "added"}]
    refused(case, "invalid or duplicate changed file")


def test_file_list_that_omits_a_changed_path_is_refused(on):
    case = Case()
    case.head["us/regulations/7-cfr/273/5.yaml"] = b"silently edited\n"
    case.files = [
        item
        for item in delta(case.base, case.head)
        if item["filename"] != "us/regulations/7-cfr/273/5.yaml"
    ]
    refused(case, "file scope differs from complete immutable tree delta")


def test_file_list_that_names_an_unchanged_path_is_refused(on):
    case = Case()
    case.files = delta(case.base, case.head) + [
        {"filename": "us/regulations/7-cfr/273/5.yaml", "status": "modified"}
    ]
    refused(case, "file scope differs from complete immutable tree delta")


@pytest.mark.parametrize("mode", ["100755", "120000"])
def test_new_module_that_is_not_a_regular_blob_is_refused(on, mode):
    case = Case(modes={CHILDREN[0]: mode})
    refused(case, "not a regular blob")


def test_old_primary_that_is_not_a_regular_blob_is_refused(on):
    case = Case()
    case.base_tree = tree(case.base, {OLD: "120000"})
    refused(case, f"{OLD} is not a regular 100644 blob on main")


def test_dependent_that_is_not_a_regular_blob_on_main_is_refused(on):
    case = Case()
    case.base_tree = tree(case.base, {IMPORTER: "100755"})
    refused(case, f"dependent {IMPORTER} on main is not a regular 100644 blob")


def test_submodule_and_truncated_tree_are_refused(on):
    case = Case()
    case.head_tree = tree(case.head)
    case.head_tree["tree"].append(
        {"path": "vendor", "type": "commit", "mode": "160000", "sha": "c" * 40}
    )
    refused(case, "not a blob or a directory")
    case = Case()
    case.base_tree = tree(case.base) | {"truncated": True}
    refused(case, "cannot be inspected completely")


@pytest.mark.parametrize("side", ["base", "head"])
@pytest.mark.parametrize("broken", [None, "x", {"a": 1}])
def test_tree_that_is_not_a_list_is_a_typed_refusal(on, side, broken):
    case = Case()
    malformed = {"truncated": False, "tree": broken}
    if side == "base":
        case.base_tree = malformed
    else:
        case.head_tree = malformed
    refused(case, "cannot be inspected completely")


@pytest.mark.parametrize(
    "path,country",
    [
        ("known-validation-gaps.yaml", "us"),
        (".github/workflows/ci.yaml", "us"),
        ("programs/us-az/snap/fy-2026.yaml", "us"),
        ("uk/statutes/1.yaml", "us"),
        ("us/sources.yaml", "us"),
        ("usa/statutes/7/1.yaml", "us"),
        ("us/statutes/.x/1.yaml", "us"),
        ("us/config/x/1.yaml", "us"),
    ],
)
def test_selector_that_names_no_module_of_its_country_is_refused(on, path, country):
    """Removing such a file and adding YAML under its name is not a split."""
    selector = ReplacementSelector(
        country, 7, HEAD, country + "/statute/7/1", path, "codex/split"
    )
    case = Case()
    case.base[path] = b"old\n"
    case.head = dict(case.base)
    del case.head[path]
    child = path.removesuffix(".yaml") + "/a/b.yaml"
    case.head[child] = b"m\n"
    case.head[companion(child)] = b"t\n"
    refused(case, "is not a module of a", selector)


class _Duck:
    country = "us"
    rulespec_path = OLD
    companion = OLD_TEST


@pytest.mark.parametrize(
    "argument,value",
    [
        ("selector", None),
        ("selector", OLD),
        ("selector", _Duck()),
        ("files", None),
        ("files", {"filename": OLD}),
        ("base_tree", None),
        ("base_tree", 7),
        ("head_tree", []),
        ("comparison", None),
        ("comparison", []),
    ],
)
def test_malformed_argument_is_a_typed_refusal(on, argument, value):
    case = Case()
    arguments = {
        "selector": SELECTOR,
        "files": delta(case.base, case.head),
        "base_tree": tree(case.base),
        "head_tree": tree(case.head),
        "comparison": {"files": delta(case.base, case.head)},
    } | {argument: value}
    with pytest.raises(SplitScopeError, match="input is malformed") as caught:
        split_scope(**arguments)
    assert [issue.check for issue in caught.value.issues] == [CHECK_SPLIT_SCOPE.id]


@pytest.mark.parametrize("field", ["rulespec_path", "country"])
def test_selector_with_a_field_that_is_not_text_is_a_typed_refusal(on, field):
    case = Case()
    selector = ReplacementSelector(
        "us", 7, HEAD, "us/regulation/7-cfr/273/4", OLD, "codex/split"
    )
    object.__setattr__(selector, field, 5)
    files = delta(case.base, case.head)
    with pytest.raises(SplitScopeError, match="input is malformed"):
        split_scope(selector, files, tree(case.base), tree(case.head), {"files": files})


@pytest.mark.parametrize("status", [["added"], {}, 7, b"added"])
def test_status_that_is_not_text_is_a_typed_refusal(on, status):
    case = Case()
    case.files = delta(case.base, case.head)
    case.files[0]["status"] = status
    refused(case, "renames nothing")


def test_tree_entry_with_an_unhashable_field_is_a_typed_refusal(on):
    case = Case()
    case.head_tree = tree(case.head)
    case.head_tree["tree"][-1]["type"] = ["blob"]
    refused(case, "cannot be inspected completely")


def test_comparison_without_a_file_list_is_a_typed_refusal(on):
    case = Case()
    files = delta(case.base, case.head)
    with pytest.raises(SplitScopeError, match="lacks its file delta"):
        split_scope(SELECTOR, files, tree(case.base), tree(case.head), {})


def test_old_companion_that_is_not_a_regular_blob_is_refused(on):
    case = Case()
    case.base_tree = tree(case.base, {OLD_TEST: "120000"})
    refused(case, f"{OLD_TEST} on main is not a regular 100644 blob")


def test_new_companion_that_is_not_a_regular_blob_is_refused(on):
    case = Case(modes={companion(CHILDREN[0]): "120000"})
    refused(case, "not a regular blob")


def test_index_that_is_not_a_regular_blob_on_main_is_refused(on):
    case = Case()
    case.base[INDEX_PATH] = b"{}\n"
    case.head[INDEX_PATH] = b'{"new": 1}\n'
    case.base_tree = tree(case.base, {INDEX_PATH: "120000"})
    refused(case, "provisions_to_rules.json on main is not a regular 100644 blob")


def test_every_changed_path_of_an_admitted_split_is_named(on):
    case = Case()
    scope = case.run()
    named = (
        {scope.replaced, scope.replaced_companion}
        | set(scope.added)
        | {companion(path) for path in scope.added}
        | {path for path, _kind in scope.dependents}
    )
    assert named == {item["filename"] for item in delta(case.base, case.head)}


def test_empty_directory_change_is_refused(on):
    case = Case()
    case.head_tree = tree(case.head)
    case.head_tree["tree"].append(
        {
            "path": ".axiom/encoding-manifests/us/regulations/7-cfr/273/4",
            "type": "tree",
            "mode": "040000",
            "sha": rra.EMPTY_TREE_SHA,
        }
    )
    refused(case, "empty directory")


def test_a_primary_that_is_not_removed_gets_one_finding_about_it(on):
    """No finding blames the companion or a missing replacement for it."""
    case = Case()
    _keep_old_primary_unchanged(case)
    _keep_old_companion(case)
    _no_new_module(case)
    error = refused(case, "does not remove")
    assert len(error.issues) == 1
    assert "companion" not in str(error) and "deletion" not in str(error)


def test_every_finding_of_one_pass_is_reported(on):
    case = Case()
    _keep_old_companion(case)
    _add_sibling_section_child(case)
    _modify_ledger(case)
    error = refused(case, "but not its companion")
    text = str(error)
    assert "273/5/a.yaml, which is not" in text
    assert "known-validation-gaps.yaml, which is not" in text
    assert len(error.issues) >= 4
    assert {issue.subject.module for issue in error.issues} >= {OLD_TEST, LEDGER}


def test_selector_decides_which_module_is_replaced(on):
    """The same change set under a selector for another module is refused."""
    other = ReplacementSelector(
        "us",
        7,
        HEAD,
        "us/regulation/7/273/5",
        "us/regulations/7-cfr/273/5.yaml",
        "codex/split-273-4",
    )
    refused(Case(), "does not remove us/regulations/7-cfr/273/5.yaml", other)


def test_in_place_admission_still_refuses_this_shape(monkeypatch):
    """The split scope adds a shape; it does not widen the in-place one."""
    monkeypatch.setattr(rra, "REVIEWED_REPLACEMENT_ENABLED", True)
    case = Case()
    files = delta(case.base, case.head)
    issue = rra.replacement_scope_issue(
        SELECTOR, files, tree(case.base), tree(case.head), {"files": files}
    )
    assert issue is not None and "removes and renames nothing" in issue
