"""Live check: how validation reads the other modules of its search roots.

The incremental waiver scope selects a waiver for a changed module of a
search root by where the module is (a sibling, a child fragment, the same
statute section) or by the (name, signature) pairs of its executable rules
(`tests/test_validation_waiver_scope_rule_lookup.py`). That is sound only
when validation reads such a module by no other route. This test fingerprints
real modules with the real engine, records the call stack of every file the
process opens, and requires, for each module of a search root that is not in
the waived module's own import closure:

- every open comes from one of the validator's known directory scans, and
- an open from a scan other than the placement index is of a file in the
  place the scope's location rule covers.

A validator change that reads a search-root module by a new route fails here.

An open outside the search roots is checked too, and the index explains an
open only inside them. A child fragment imports a module outside every place
of the location rule: the child-fragment check reads it, and the read set
must hold it.

The federal slot check is a fifth read: for a waived state module in a
directory that a program's state scope holds, it derives the program's
federal slots from the federal scope's import closure. A second fixture with
a program checks that those opens are explained by the scope's slot rule.

Limits: the engine child process is not traced; no fixture module is in a
statute section four levels deep or has child fragments with exception lists,
so those two scans are checked by place only when they run.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path, PurePosixPath

import pytest

from axiom_encode import cli
from axiom_encode.harness.validator_pipeline import (
    _rulespec_resolution_cache_scope,
    _rulespec_rule_names_from_file_cached,
)
from axiom_encode.repo_routing import _rulespec_routing_cache_scope
from axiom_encode.validation_waiver_scope import _ReadSets
from tests import test_validation_waiver_incremental_invariant as invariant
from tests import test_validation_waiver_read_set_live_trace as live

_INDEX = "_rulespec_executable_index_for_roots"
_SIBLING = "find_sibling_rule_name_collision_issues"
_CHILD = frozenset(
    {
        "find_child_fragment_reencoding_issues",
        "find_missing_child_exception_import_issues",
    }
)
_SECTION = "_same_section_output_terms"
_NAMES = "find_rule_names_taken_above_or_below"
# The federal slot check's derivation, and its cache's digests of the files.
_SLOT = frozenset({"program_slots", "load_closure", "_formula_texts"})
_SCANS = frozenset({_INDEX, _SIBLING, _SECTION, _NAMES}) | _CHILD | _SLOT

_CASE = live._CASE
# Modules that are no sibling of a fixture module, are not below one and are
# in no statute section: validation may read them for the index only.
_FAR = ("us/regulations/9/far.yaml", "us-ca/policies/9/far.yaml")
# A child fragment of module 2 and a module of a deep statute section.
_CHILD_FRAGMENT = f"{_CASE.module_path(2).removesuffix('.yaml')}/a.yaml"
# The module of the provision that contains module 2.
_ABOVE = f"{PurePosixPath(_CASE.module_path(2)).parent}.yaml"
# A module that only the child fragment imports, outside every place of the
# location rule: the child-fragment check reads the exported rule names of a
# child's imports. (The check drops the import's jurisdiction prefix and
# resolves it in the child's own jurisdiction.)
_CHILD_IMPORT = "us-ca/statutes/9/child-import.yaml"


class _StackTrace:
    def __init__(self) -> None:
        self.root: str | None = None
        self.opens: list[tuple[str, frozenset[str]]] = []

    def hook(self, event: str, args: tuple) -> None:
        if self.root is None or event != "open":
            return
        raw = args[0] if args else None
        if raw is None or isinstance(raw, int):
            return
        try:
            path = os.path.realpath(os.fsdecode(os.fspath(raw)))
        except (TypeError, ValueError, OSError):
            return
        if not path.startswith(self.root + os.sep):
            return
        names = set()
        frame = sys._getframe(1)
        while frame is not None:
            names.add(frame.f_code.co_name)
            frame = frame.f_back
        self.opens.append(
            (Path(path).relative_to(self.root).as_posix(), frozenset(names))
        )


_TRACE = _StackTrace()
_HOOKED = False


@pytest.fixture(scope="module")
def repository(real_engine, tmp_path_factory):
    global _HOOKED
    if not _HOOKED:
        # An audit hook cannot be removed. It records only while a root is set.
        sys.addaudithook(_TRACE.hook)
        _HOOKED = True
    parent = tmp_path_factory.mktemp("waiver-rule-lookup-trace")
    root = parent / "rulespec-us"
    for index in range(len(_CASE.values)):
        invariant._write_yaml(
            root / _CASE.module_path(index), invariant._module_payload(_CASE, index)
        )
        invariant._write_yaml(
            root / _CASE.companion_path(index),
            invariant._companion_payload(_CASE, index),
        )
    for extra in (*_FAR, _ABOVE, _CHILD_FRAGMENT, _CHILD_IMPORT):
        payload = invariant._far_payload(_CASE, "unrelated")
        if extra == _CHILD_FRAGMENT:
            payload["imports"] = ["us-ca:statutes/9/child-import#total_far"]
        invariant._write_yaml(root / extra, payload)
    invariant._write_yaml(
        root / "known-validation-gaps.yaml", {"validate_failures": {}}
    )
    corpus, release = invariant._corpus(parent, _CASE)
    invariant._bind_toolchain(root, release)
    return root.resolve(), corpus, release, real_engine.root


def _fingerprint(repository, module: str) -> list[tuple[str, frozenset[str]]]:
    root, corpus, release, engine = repository
    invariant._rulespec_executable_index_for_roots.cache_clear()
    _rulespec_rule_names_from_file_cached.cache_clear()
    _TRACE.opens.clear()
    _TRACE.root = os.path.realpath(root)
    try:
        cli._fingerprint_validation_waiver_modules(
            [Path(module)],
            root=root,
            corpus_path=corpus,
            axiom_rules_path=engine,
            corpus_release=release,
        )
    finally:
        _TRACE.root = None
    return list(_TRACE.opens)


def _unexplained(root: Path, module: str, opens) -> list[tuple[str, list[str]]]:
    """Return the opens of search-root modules that the scope does not cover."""

    with _rulespec_routing_cache_scope(), _rulespec_resolution_cache_scope():
        reader = _ReadSets(root, ())
        closure, upstream_roots, _composition = reader.read_set(
            module, include_index_files=False
        )
        slot_keys = reader.slot_keys(root / module)
    search_names = {root_path.name for root_path in upstream_roots}
    waived = PurePosixPath(module)
    problems = []
    for opened, stack in opens:
        path = PurePosixPath(opened)
        if opened in closure or path.suffix != ".yaml" or opened.endswith(".test.yaml"):
            continue
        if path.parts[0] == "programs":
            # A change under `programs/` forces the full audit.
            continue
        scans = stack & _SCANS
        if not scans:
            problems.append((opened, ["no known scan"]))
            continue
        sibling = path.parent == waived.parent
        below = waived.with_suffix("") in path.parents
        section = (
            len(waived.parts) >= 5
            and waived.parts[1] == "statutes"
            and path.parts[:4] == waived.parts[:4]
        )
        covered = (
            # The index reads the search roots only; an open elsewhere is
            # not explained by it.
            (_INDEX in scans and path.parts[0] in search_names)
            or (_SIBLING in scans and sibling)
            or (scans & _CHILD and below)
            or (_NAMES in scans and (below or path.with_suffix("") in waived.parents))
            or (_SECTION in scans and section)
            or (
                scans & _SLOT
                and (slot_keys is None or reader.key(root / opened) in slot_keys)
            )
        )
        if not covered:
            problems.append((opened, sorted(scans)))
    return problems


@pytest.mark.parametrize("index", range(len(_CASE.values)))
def test_search_root_modules_are_read_only_by_the_known_scans(repository, index: int):
    root = repository[0]
    module = _CASE.module_path(index)

    opens = _fingerprint(repository, module)

    by_path: dict[str, set[str]] = {}
    for opened, stack in opens:
        by_path.setdefault(opened, set()).update(stack & _SCANS)
    # The tracer sees the real scans: the index reads the far modules of the
    # waived module's search roots, and the sibling scan reads a sibling.
    jurisdiction = _CASE.jurisdictions[index]
    for far in _FAR:
        if far.split("/")[0] in {"us", jurisdiction}:
            assert by_path[far] == {_INDEX}, by_path.get(far)
        else:
            assert far not in by_path
    siblings = [
        _CASE.module_path(other)
        for other, owner in enumerate(_CASE.jurisdictions)
        if owner == jurisdiction and other != index
    ]
    assert siblings and all(_SIBLING in by_path[sibling] for sibling in siblings)
    assert _unexplained(root, module, opens) == []


def test_child_fragment_scan_reads_below_the_waived_module(repository):
    module = _CASE.module_path(2)

    opens = _fingerprint(repository, module)

    scans = set().union(
        *(stack & _SCANS for opened, stack in opens if opened == _CHILD_FRAGMENT)
    )
    assert scans & _CHILD, scans
    # The child's import is read too, and the read set holds it.
    import_scans = set().union(
        *(stack & _SCANS for opened, stack in opens if opened == _CHILD_IMPORT)
    )
    assert import_scans & _CHILD, import_scans
    assert _unexplained(repository[0], module, opens) == []


def test_the_rule_name_check_reads_above_and_below_the_waived_module(repository):
    module = _CASE.module_path(2)

    opens = _fingerprint(repository, module)

    read = {opened for opened, stack in opens if _NAMES in stack}
    assert {_ABOVE, _CHILD_FRAGMENT} <= read
    assert not read & set(_FAR)
    assert _unexplained(repository[0], module, opens) == []


def test_a_childs_import_outside_the_read_set_is_reported(repository, monkeypatch):
    """Known-bad: a read set without the child modules' imports."""

    module = _CASE.module_path(2)
    monkeypatch.setattr(_ReadSets, "child_modules", lambda self, module: [])

    problems = _unexplained(repository[0], module, _fingerprint(repository, module))

    assert [opened for opened, _scans in problems] == [_CHILD_IMPORT]


@pytest.mark.parametrize("route", ["new", "sibling-scan-elsewhere"])
def test_a_new_route_to_a_search_root_module_is_reported(
    repository, monkeypatch, route: str
):
    """Known-bad: a validator change reads a far module outside the index."""

    root = repository[0]
    module = _CASE.module_path(2)
    original = cli.ValidatorPipeline.validate

    def find_sibling_rule_name_collision_issues():
        (root / _FAR[0]).read_text(encoding="utf-8")

    def validate(self, rulespec_file, skip_reviewers=False):
        if route == "new":
            (root / _FAR[0]).read_text(encoding="utf-8")
        else:
            # A known scan that reads outside its place.
            find_sibling_rule_name_collision_issues()
        return original(self, rulespec_file, skip_reviewers=skip_reviewers)

    monkeypatch.setattr(cli.ValidatorPipeline, "validate", validate)

    problems = _unexplained(root, module, _fingerprint(repository, module))

    expected = ["no known scan"] if route == "new" else [_SIBLING]
    assert problems == [(_FAR[0], expected)]


# The federal slot check reads this module for us-ca module 3, whose
# directory the program's state scope holds. It is no sibling, not below a
# waived module and in no section of one, and shares no placement pair.
_SLOT_READER = "us/regulations/9/slot-reader.yaml"
_SLOT_PROGRAM = "programs/us-ca/demo/fy-2026.yaml"


@pytest.fixture(scope="module")
def program_repository(repository, tmp_path_factory):
    source, corpus, release, engine = repository
    root = tmp_path_factory.mktemp("waiver-slot-trace") / "rulespec-us"
    shutil.copytree(source, root, symlinks=True)
    reader = invariant._far_payload(_CASE, "unrelated")
    reader["rules"][1]["name"] = "slot_reader_total"
    # `total_3` is defined by the state module only: a federal slot.
    reader["rules"][1]["versions"][0]["formula"] = "amount_far + total_3"
    invariant._write_yaml(root / _SLOT_READER, reader)
    invariant._write_yaml(
        root / _SLOT_PROGRAM,
        {
            "program": "us-ca/demo",
            "period": "2026-01",
            "outputs": ["slot_reader_total"],
            "scope": {
                "federal": ["regulations/9/slot-reader"],
                "state": ["statutes/1/3"],
            },
        },
    )
    return root.resolve(), corpus, release, engine


def test_federal_slot_reads_are_explained_by_the_slot_rule(program_repository):
    root = program_repository[0]
    module = _CASE.module_path(3)

    opens = _fingerprint(program_repository, module)

    reader_stacks = [stack for opened, stack in opens if opened == _SLOT_READER]
    # The index reads the reader too (it is in a search root); the slot
    # derivation opens it apart from the index.
    assert any(stack & _SLOT and _INDEX not in stack for stack in reader_stacks)
    assert _unexplained(root, module, opens) == []


def test_a_slot_read_without_the_slot_rule_is_reported(program_repository, monkeypatch):
    """Known-bad: the scope without its slot rule misses the reader."""

    root = program_repository[0]
    module = _CASE.module_path(3)
    opens = _fingerprint(program_repository, module)
    monkeypatch.setattr(_ReadSets, "slot_keys", lambda self, module: frozenset())

    problems = _unexplained(root, module, opens)

    assert [opened for opened, _scans in problems] == [_SLOT_READER]
