"""A composition waiver is audited again only when its composed program can change.

Validating a composition module finds its owning ProgramSpec and runs the
composer on it. The composer loads every YAML file of the checkout first. The
incremental scope used to select every composition for any changed module.
It now selects one only when:

- a ProgramSpec scope reaches the changed path (the ownership scan and the
  compile of the composed program read exactly those files), or
- the changed file can change whether the composer's load succeeds, at the
  head or at the base, or
- the ProgramSpec scopes cannot be established.

The selector tests below run everywhere. The tests with ``real_composer`` run
the pinned composer (CI's real-engine job) and check the two facts the rule
rests on: a file the predicate accepts does not change a composed program, and
a file the composer refuses is one the predicate refuses.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
import yaml

from axiom_encode import validation_waiver_scope as scope
from axiom_encode.validation_waiver_scope import (
    _ReadSets,
    composer_index_work,
    composer_loads,
    select_validation_waiver_scope,
)
from tests.test_validation_waiver_scope import _module
from tests.test_validation_waiver_scope_signed_pr import (
    _companion,
    _composition,
    _manifest,
)

COMPOSITION = "us-az/policies/des/snap/composition.yaml"
TARIFF = "us/policies/tariff/ch01.yaml"
OUTSIDE = "us-tx/statutes/outside.yaml"
MODULE_BYTES = b"format: rulespec/v1\nrules: []\n"


def _program(root: Path, name: str, scope_text: str) -> str:
    relative = f"programs/{name}/fy-2026.yaml"
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"program: {name}\nperiod: '2026'\noutputs:\n  - demo\n{scope_text}",
        encoding="utf-8",
    )
    return relative


def _repository(root: Path) -> None:
    """Two programs, each with one composition, and a module outside both."""

    _composition(root, COMPOSITION)
    _composition(root, TARIFF)
    _module(root, "us/regulations/7-cfr/273/9.yaml", imports=("us:statutes/7/2014",))
    _module(root, "us/statutes/7/2014.yaml")
    _module(
        root,
        "us-az/policies/des/snap/standard.yaml",
        imports=("us:regulations/7-cfr/273/9",),
    )
    _module(root, "us/policies/tariff/table.yaml")
    _module(root, OUTSIDE)
    _program(
        root,
        "us-az/snap",
        "scope:\n  state:\n    - policies/des/snap/composition\n"
        "    - policies/des/snap/standard\n"
        "    - policies/des/snap/not-yet-encoded\n",
    )
    _program(
        root,
        "us/tariff/ch01",
        "scope:\n  federal:\n    - policies/tariff/ch01\n"
        "    - us:policies/tariff/table\n",
    )


def _new(path: str) -> bytes | None:
    """Every changed path is new at the base."""
    return None


def _same(path: str) -> bytes | None:
    """Every changed path held a plain module at the base."""
    return MODULE_BYTES


def _select(root: Path, changed: set[str], *, base=_new, waivers=None):
    return select_validation_waiver_scope(
        waivers or [COMPOSITION, TARIFF, OUTSIDE],
        root=root,
        changed_paths=changed,
        base_content=base,
    )


# What a ProgramSpec scope does not reach does not select a composition.


@pytest.mark.parametrize("base", [_new, _same], ids=["added", "modified"])
def test_module_outside_every_scope_selects_no_composition(tmp_path: Path, base):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    selection = _select(root, {changed}, base=base)

    assert selection.scope == "incremental"
    assert selection.paths == ()


def test_signed_change_outside_every_scope_selects_no_composition(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _repository(root)
    module = "us-ny/policies/otda/block-7.yaml"
    _module(root, module)
    changed = {module, _companion(root, module), _manifest(root, module)}

    selection = _select(root, changed)

    assert selection.scope == "incremental"
    assert selection.paths == ()


# Known-bad: a module inside a composition's closure changes.


@pytest.mark.parametrize(
    "changed",
    [
        # A scope target of the owning ProgramSpec.
        "us-az/policies/des/snap/standard.yaml",
        # Imported by a scope target.
        "us/regulations/7-cfr/273/9.yaml",
        # Imported by a module that a scope target imports.
        "us/statutes/7/2014.yaml",
        # A scope target written with an explicit prefix.
        "us/policies/tariff/table.yaml",
    ],
)
def test_module_inside_a_program_closure_selects_every_composition(
    tmp_path: Path, changed: str
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    # Only the composition rule is under test: OUTSIDE is in another state, so
    # the placement search of a federal module does not reach it.
    selection = _select(root, {changed}, base=_same, waivers=[COMPOSITION, TARIFF])

    assert selection.scope == "incremental"
    # The ownership scan follows every ProgramSpec, so a module that one
    # scope reaches can change the owner of any composition.
    assert set(selection.paths) == {COMPOSITION, TARIFF}
    for path in (COMPOSITION, TARIFF):
        assert any(
            reason
            in {
                f"a ProgramSpec scope reads changed path: {changed}",
                f"validation searches changed module: {changed}",
                f"validation reads changed path: {changed}",
            }
            for reason in selection.reasons[path]
        ), selection.reasons[path]


def test_closure_rule_alone_selects_a_composition_of_another_jurisdiction(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "us-az/policies/des/snap/standard.yaml"

    selection = _select(root, {changed}, base=_same, waivers=[TARIFF])

    # us-az is not a placement search root of a federal waiver.
    assert selection.paths == (TARIFF,)
    assert selection.reasons[TARIFF] == [
        f"a ProgramSpec scope reads changed path: {changed}"
    ]


def test_adding_a_scope_target_that_did_not_exist_selects_every_composition(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    added = "us-az/policies/des/snap/not-yet-encoded.yaml"
    _module(root, added)

    selection = _select(root, {added}, waivers=[TARIFF])

    assert selection.paths == (TARIFF,)
    assert selection.reasons[TARIFF] == [
        f"a ProgramSpec scope reads changed path: {added}"
    ]


def test_adding_an_import_target_that_did_not_exist_selects_every_composition(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    _module(
        root,
        "us/policies/tariff/table.yaml",
        imports=("us:policies/tariff/overlay",),
    )
    before = _select(root, {OUTSIDE}, base=_same, waivers=[COMPOSITION])
    added = "us/policies/tariff/overlay.yaml"
    _module(root, added)

    selection = _select(root, {added}, waivers=[COMPOSITION])

    assert before.paths == ()
    assert selection.paths == (COMPOSITION,)


def test_companion_selects_a_composition_only_inside_a_program_closure(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    _module(
        root,
        "us-az/policies/des/snap/standard.yaml",
        imports=("us:regulations/7-cfr/273/9", "us-az:policies/des/snap/case.test"),
    )
    inside = "us-az/policies/des/snap/case.test.yaml"
    _module(root, "us-az/policies/des/snap/case.yaml")
    (root / inside).write_text("cases: []\n", encoding="utf-8")
    outside = _companion(root, OUTSIDE)

    read = _select(root, {inside}, waivers=[TARIFF])
    unread = _select(root, {outside}, waivers=[TARIFF])

    assert read.paths == (TARIFF,)
    assert unread.paths == ()


# The composer's load is shared: one file it refuses fails every composition.


def test_module_selects_every_composition_without_the_base_revision(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    selection = _select(root, {changed}, base=None)

    assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert selection.reasons[TARIFF] == [
        f"composer loads changed file, and its base version was not given: {changed}"
    ]


# Known-bad: the base version broke the composer's load and the head repairs
# it. Every composition failed at the base and no longer fails that way.
@pytest.mark.parametrize(
    "earlier",
    [
        b"format: rulespec/v1\nimports: us:statutes/1\nrules: []\n",
        b"format: rulespec/v1\nimports:\n  - ./peer\nrules: []\n",
        b"- format: rulespec/v1\n",
        b"format: [unclosed\n",
        b"\xff\xfe",
    ],
    ids=["imports-string", "import-without-prefix", "list-root", "not-yaml", "bytes"],
)
def test_module_that_the_composer_refused_at_the_base_selects_every_composition(
    tmp_path: Path, earlier: bytes
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "us-ny/statutes/repaired.yaml"
    _module(root, changed)

    selection = _select(root, {changed}, base=lambda path: earlier)

    if earlier in (b"format: [unclosed\n", b"\xff\xfe"):
        # A base version that does not parse at all is not a plain module:
        # the full audit, which holds every composition.
        assert selection.scope == "full"
        assert selection.fallback_reason.startswith(
            "the base version of changed module "
        )
        return
    assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert selection.reasons[COMPOSITION] == [
        f"composer could not load the base version of changed file: {changed}"
    ]


def test_module_that_the_composer_refuses_at_the_head_selects_every_composition(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    _module(root, "us-ny/statutes/peer.yaml")
    changed = "us-ny/statutes/relative.yaml"
    # An import without a jurisdiction prefix is valid RuleSpec and resolves
    # beside the importing file. The composer refuses it.
    _module(root, changed, imports=("./peer",))

    selection = _select(root, {changed})

    assert selection.scope == "incremental"
    assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert selection.reasons[COMPOSITION] == [
        f"composer cannot load changed file as a corpus file: {changed}"
    ]


@pytest.mark.parametrize(
    ("text", "loads"),
    [
        (b"format: rulespec/v1\nrules: []\n", True),
        (b"", True),
        (b"# only a comment\n", True),
        (b"format: rulespec/v1\nimports: []\n", True),
        (
            b"format: rulespec/v1\nimports:\n  - us:statutes/1\n  - ' us-az:a/b '\n",
            True,
        ),
        (b"imports: null\n", True),
        (b"imports: ''\n", True),
        (b"imports: us:statutes/1\n", False),
        (b"imports:\n  us: statutes/1\n", False),
        (b"imports:\n  - statutes/1\n", False),
        (b"imports:\n  - ':statutes/1'\n", False),
        (b"imports:\n  - 'us:'\n", False),
        (b"imports:\n  - 7\n", False),
        (b"- a\n", False),
        (b"text\n", False),
        (b"7\n", False),
        (b"a: [\n", False),
        (b"a: 2026-13-45\n", False),
        (b"\xff", False),
        # Nesting (the root mapping is level 1): at the limit it loads; one
        # level more is a refusal, also in a value that no other rule reads.
        (b"a: " + b"[" * 63 + b"]" * 63 + b"\n", True),
        (b"a: " + b"[" * 64 + b"]" * 64 + b"\n", False),
        (b"note: " + b"{a: " * 70 + b"1" + b"}" * 70 + b"\n", False),
        # An alias repeats a value without its bytes: neither the size nor
        # the composer's work is bounded by the file.
        (b"a: &x 1\nb: *x\n", False),
        (b"a: &x 1\n", False),
        (b"rules: &r []\n", False),
    ],
)
def test_composer_load_predicate(text: bytes, loads: bool):
    assert composer_loads(text) is loads


def _formula_file(identifiers: int, *, rules: int = 1, prefix: str = "v") -> str:
    body = "".join(
        f"- name: r{rule}\n  kind: derived\n  versions:\n  - formula: '"
        + " + ".join(f"{prefix}{rule}_{index}" for index in range(identifiers))
        + "'\n"
        for rule in range(rules)
    )
    return "rules:\n" + body


def test_a_small_file_of_many_nodes_selects_every_composition(
    tmp_path: Path, monkeypatch
):
    # Bytes do not bound the composer's parse: one list of short scalars
    # costs far more time and memory than long lines of the same size. The
    # selector stops its own parse at the event budget and never constructs
    # such a file.
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "oracle-coverage-pending.yaml"
    monkeypatch.setattr(scope, "COMPOSER_EVENT_LIMIT", 1_000)
    (root / changed).write_bytes(b"x: [" + b",".join([b"a"] * 1_000) + b"]\n")
    constructed: list[str] = []
    real_safe_load = yaml.safe_load

    def counting_safe_load(text):
        constructed.append(text[:20])
        return real_safe_load(text)

    monkeypatch.setattr(scope.yaml, "safe_load", counting_safe_load)

    selection = _select(root, {changed}, base=lambda path: b"pending: []\n")

    assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert selection.reasons[TARIFF][0].startswith(
        "composer parses changed files of over 1000 YAML events"
    )
    assert not any(text.startswith("x: [") for text in constructed)


def test_the_event_budget_stops_the_parse_before_construction(monkeypatch):
    def refuse(text):
        raise AssertionError("safe_load must not run over the event budget")

    monkeypatch.setattr(scope.yaml, "safe_load", refuse)
    raw = b"x: [" + b",".join([b"a"] * 100) + b"]\n"

    payload, events = scope._composer_payload(raw, event_budget=50)

    assert payload is None
    assert events == 51
    assert not composer_loads(raw, event_budget=50)


def test_the_event_budget_is_exact():
    raw = b"x: [a, b]\n"
    events = scope._composer_payload(raw)[1]

    assert scope._composer_payload(raw, event_budget=events)[0] == {"x": ["a", "b"]}
    assert scope._composer_payload(raw, event_budget=events - 1)[0] is None


def test_a_file_after_the_byte_bound_is_not_parsed(tmp_path: Path, monkeypatch):
    root = tmp_path / "rulespec-us"
    _repository(root)
    first, second = "tests/fixtures/one.yaml", "tests/fixtures/two.yaml"
    (root / "tests/fixtures").mkdir(parents=True)
    (root / first).write_text("a: 1\n", encoding="utf-8")
    (root / second).write_text("b: 2\n", encoding="utf-8")
    monkeypatch.setattr(scope, "COMPOSER_FILE_BYTES_LIMIT", 7)
    parsed: list[bytes] = []
    real_payload = scope._composer_payload

    def recording_payload(raw, **kwargs):
        parsed.append(raw)
        return real_payload(raw, **kwargs)

    monkeypatch.setattr(scope, "_composer_payload", recording_payload)

    selection = _select(root, {first, second}, base=lambda path: b"x: 0\n")

    assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert b"b: 2\n" not in parsed
    assert selection.reasons[TARIFF][0].startswith(
        "composer loads changed files of over 7 bytes in all"
    )


def test_a_base_version_over_the_event_budget_selects_every_composition(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "oracle-coverage-pending.yaml"
    (root / changed).write_text("pending: []\n", encoding="utf-8")
    monkeypatch.setattr(scope, "COMPOSER_EVENT_LIMIT", 100)
    big_base = b"x: [" + b",".join([b"a"] * 200) + b"]\n"

    selection = _select(root, {changed}, base=lambda path: big_base)
    small = _select(root, {changed}, base=lambda path: b"pending: [a]\n")

    assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert selection.reasons[TARIFF][0].startswith(
        "composer parsed base versions of changed files of over 100 YAML events"
    )
    assert small.paths == ()


def test_composer_index_work_bounds_the_composers_quadratic_cost():
    # One rule with k unique identifiers: the composer checks each against
    # its list of the rule's identifiers and of the file's identifiers.
    small = composer_index_work(yaml.safe_load(_formula_file(100)))
    large = composer_index_work(yaml.safe_load(_formula_file(10_000)))

    assert small >= 100 * 100
    assert large >= 10_000 * 10_000
    assert large > scope.COMPOSER_INDEX_WORK_LIMIT
    assert composer_index_work({"rules": "text"}) == 0
    assert composer_index_work({"pending": [1, 2]}) == 0


def test_a_changed_file_with_heavy_formulas_selects_every_composition(
    tmp_path: Path,
):
    # The file loads, but the composer's index of it would take long enough
    # to reach the composer's timeout, which fails every composition.
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "oracle-coverage-pending.yaml"
    (root / changed).write_text(_formula_file(10_100), encoding="utf-8")

    heavy = _select(root, {changed}, base=lambda path: b"pending: []\n")
    (root / changed).write_text(_formula_file(100), encoding="utf-8")
    light = _select(root, {changed}, base=lambda path: b"pending: []\n")

    assert heavy.scope == light.scope == "incremental"
    assert set(heavy.paths) == {COMPOSITION, TARIFF}
    assert heavy.reasons[TARIFF] == [
        "composer index work of the changed files is over "
        f"{scope.COMPOSER_INDEX_WORK_LIMIT}: {changed}"
    ]
    assert light.paths == ()


def test_the_composer_bounds_hold_for_all_changed_files_together(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    first, second = "tests/fixtures/one.yaml", "tests/fixtures/two.yaml"
    (root / "tests/fixtures").mkdir(parents=True)
    for changed in (first, second):
        (root / changed).write_text(_formula_file(30), encoding="utf-8")
    one = composer_index_work(yaml.safe_load(_formula_file(30)))
    size = len(_formula_file(30).encode())

    def select(changed):
        return _select(root, changed, base=lambda path: b"pending: []\n")

    monkeypatch.setattr(scope, "COMPOSER_INDEX_WORK_LIMIT", one + one // 2)
    assert select({first}).paths == ()
    by_work = select({first, second})
    monkeypatch.setattr(scope, "COMPOSER_INDEX_WORK_LIMIT", 10**12)
    monkeypatch.setattr(scope, "COMPOSER_FILE_BYTES_LIMIT", size + size // 2)
    assert select({first}).paths == ()
    by_bytes = select({first, second})

    monkeypatch.setattr(scope, "COMPOSER_FILE_BYTES_LIMIT", 16 * 1024 * 1024)
    events = scope._composer_payload(_formula_file(30).encode())[1]
    monkeypatch.setattr(scope, "COMPOSER_EVENT_LIMIT", events + events // 2)
    assert select({first}).paths == ()
    constructed: list[str] = []
    real_safe_load = yaml.safe_load

    def counting_safe_load(text):
        constructed.append(text)
        return real_safe_load(text)

    monkeypatch.setattr(scope.yaml, "safe_load", counting_safe_load)
    by_events = select({first, second})
    monkeypatch.setattr(scope.yaml, "safe_load", real_safe_load)
    # The second file's parse stops at the budget that the first one left:
    # one head file is constructed, not two.
    assert constructed.count(_formula_file(30)) == 1

    assert set(by_work.paths) == set(by_bytes.paths) == {COMPOSITION, TARIFF}
    assert set(by_events.paths) == {COMPOSITION, TARIFF}
    assert by_events.reasons[TARIFF][0].startswith(
        f"composer parses changed files of over {events + events // 2} YAML events"
    )
    assert by_work.reasons[TARIFF][0].startswith("composer index work")
    assert by_bytes.reasons[TARIFF][0].startswith(
        f"composer loads changed files of over {size + size // 2} bytes in all"
    )


def test_unread_yaml_selects_a_composition_only_when_the_load_can_change(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "oracle-coverage-pending.yaml"
    (root / changed).write_text("pending: []\n", encoding="utf-8")
    script = "tests/test_inputs.py"
    (root / "tests").mkdir()
    (root / script).write_text("x = 1\n", encoding="utf-8")

    def base(earlier: bytes):
        return lambda path: earlier

    loaded = _select(root, {changed, script}, base=base(b"pending: [a]\n"))
    refused_before = _select(root, {changed, script}, base=base(b"- a\n"))
    (root / changed).write_text("- a\n", encoding="utf-8")
    refused_now = _select(root, {changed, script}, base=base(b"pending: []\n"))

    assert loaded.scope == refused_before.scope == refused_now.scope == "incremental"
    assert loaded.paths == ()
    assert set(refused_before.paths) == set(refused_now.paths) == {COMPOSITION, TARIFF}
    assert refused_now.reasons[TARIFF] == [
        f"composer cannot load changed file as a corpus file: {changed}"
    ]


# Scopes that cannot be established select every composition.


@pytest.mark.parametrize(
    "spec",
    [
        "program: us-ca/demo\nscope: [unclosed\n",
        "- a list\n",
        "program: us-ca/demo\nscope:\n  state: policies/a\n",
        "program: us-ca/demo\nscope:\n  state:\n    - 7\n",
        "program: us-ca/demo\nscope:\n  state:\n    - ../outside\n",
        "program: 7\nscope:\n  state:\n    - policies/a\n",
        "program: us-ca/demo\nscope: text\n",
        "program: us-ca/demo\nscope:\n  state:\n    - policies/a\nscope: {}\n",
    ],
    ids=[
        "not-yaml",
        "list-root",
        "entries-not-a-list",
        "entry-not-a-string",
        "entry-not-a-target",
        "program-not-a-string",
        "scope-not-a-mapping",
        "duplicate-key",
    ],
)
def test_unestablished_program_scope_selects_every_composition(
    tmp_path: Path, spec: str
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    odd = root / "programs/us-ca/demo/fy-2026.yaml"
    odd.parent.mkdir(parents=True)
    odd.write_text(spec, encoding="utf-8")
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    selection = _select(root, {changed})

    assert selection.scope == "incremental"
    assert selection.paths == (COMPOSITION, TARIFF)
    assert selection.reasons[TARIFF] == [
        "ProgramSpec scopes could not be established; composition reads every "
        f"changed path: {changed}"
    ]


def test_program_without_a_scope_does_not_unsettle_the_others(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _repository(root)
    _program(root, "us-ca/unscoped", "")
    _program(root, "us-ca/empty", "scope:\n  jurisdictions:\n    - us-ca\n")
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    assert _select(root, {changed}).paths == ()


def test_unclassifiable_module_inside_a_closure_selects_every_composition(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    _module(root, "us/policies/tariff/table.yaml", imports=("data/terminal#value",))
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    selection = _select(root, {changed})

    assert selection.paths == (COMPOSITION, TARIFF)
    assert all(
        reasons[0].startswith("ProgramSpec scopes could not be established")
        or reasons[0].startswith("validation read set could not be established")
        for reasons in selection.reasons.values()
    )


def test_unclassifiable_module_outside_every_closure_selects_nothing(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _repository(root)
    _module(root, "us-tx/statutes/odd.yaml", imports=("data/terminal#value",))
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    assert _select(root, {changed}, waivers=[COMPOSITION, TARIFF]).paths == ()


def test_file_that_the_composer_names_by_checkout_path_audits_every_composition(
    tmp_path: Path,
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    # The composer reads "us:policies/tariff/table" as this file, below the
    # checkout root, and then follows imports by its own rule.
    named = root / "policies/tariff/table.yaml"
    named.parent.mkdir(parents=True)
    named.write_bytes(MODULE_BYTES)
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    selection = _select(root, {changed}, waivers=[COMPOSITION, TARIFF])

    # Checkout admission refuses a content directory at the checkout root
    # today, which is the full audit, so the scope walk's own refusal of such
    # a file is a second guard. The walk keeps the absent file's key: adding
    # the file is a change that selects.
    assert selection.scope == "full"
    assert selection.paths == (COMPOSITION, TARIFF)
    shutil.rmtree(root / "policies")
    with (
        scope._rulespec_routing_cache_scope(),
        scope._rulespec_resolution_cache_scope(),
    ):
        reader = _ReadSets(root.resolve(), ())
        keys = reader._established_program_scope_keys(root.resolve() / "us")
        assert keys is not None
        assert reader.key(named.resolve()) in keys


def test_changed_program_spec_still_forces_the_full_audit(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _repository(root)

    selection = _select(root, {"programs/us-az/snap/fy-2026.yaml"}, base=_same)

    assert selection.scope == "full"


def test_program_scopes_are_walked_once_for_all_compositions(
    tmp_path: Path, monkeypatch
):
    root = tmp_path / "rulespec-us"
    _repository(root)
    more = [f"us/policies/tariff/ch{index:02d}.yaml" for index in range(2, 30)]
    for path in more:
        _composition(root, path)
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)
    walks: list[Path] = []
    original = _ReadSets._established_program_scope_keys

    def walk(self, content_root):
        walks.append(content_root)
        return original(self, content_root)

    monkeypatch.setattr(_ReadSets, "_established_program_scope_keys", walk)

    selection = _select(root, {changed}, waivers=[COMPOSITION, TARIFF, *more])

    assert selection.paths == ()
    # Once per content root of a composition waiver: us and us-az.
    assert sorted(path.name for path in walks) == ["us", "us-az"]


def test_no_composition_waiver_means_no_program_scope_walk(tmp_path: Path, monkeypatch):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "us-ny/statutes/new.yaml"
    _module(root, changed)

    def never(self, content_root):
        raise AssertionError(content_root)

    monkeypatch.setattr(_ReadSets, "_established_program_scope_keys", never)

    assert _select(root, {changed}, waivers=[OUTSIDE]).paths == ()


def test_partition_selection_is_its_share_of_the_whole(tmp_path: Path):
    root = tmp_path / "rulespec-us"
    _repository(root)
    changed = "us/statutes/7/2014.yaml"
    waivers = [COMPOSITION, TARIFF, OUTSIDE, "us/policies/tariff/table.yaml"]

    whole = _select(root, {changed}, base=_same, waivers=waivers)
    parts = [_select(root, {changed}, base=_same, waivers=[path]) for path in waivers]

    assert set(whole.paths) == {path for part in parts for path in part.paths}
    assert whole.reasons == {
        path: reasons for part in parts for path, reasons in part.reasons.items()
    }


# The pinned composer. These run in CI's real-engine job.

SPEC = """\
program: us-az/demo
period: '2026'
outputs:
  - demo_amount
acknowledged_incomplete:
  - demo_amount
scope:
  federal:
    - policies/demo/base
  state:
    - policies/demo/composition
"""
RULES = """\
format: rulespec/v1
module:
  summary: Demo.
rules:
  - name: {name}
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '{value}'
"""


def _composer_repository(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    files = {
        "programs/us-az/demo/fy-2026.yaml": SPEC,
        "us/policies/demo/base.yaml": RULES.format(name="demo_rate", value="0.25"),
        "us-az/policies/demo/composition.yaml": (
            "format: rulespec/v1\nmodule:\n  kind: composition\nrules: []\n"
        ),
        "us-tx/statutes/outside.yaml": RULES.format(name="other", value="1"),
        "known-validation-gaps.yaml": "validate_failures: {}\n",
        ".github/workflows/checks.yml": "name: checks\non: push\njobs: {}\n",
    }
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return root


def _compose(composer: Path, root: Path) -> tuple[int, bytes]:
    output = root.parent / "composed.yaml"
    output.unlink(missing_ok=True)
    result = subprocess.run(
        [
            str(composer),
            str(root / "programs/us-az/demo/fy-2026.yaml"),
            "-o",
            str(output),
            "--rulespec-root",
            str(root),
        ],
        cwd=root,
        capture_output=True,
        check=False,
        timeout=300,
    )
    return result.returncode, output.read_bytes() if output.is_file() else b""


ACCEPTED = {
    "added-module": (
        "us-ny/statutes/new.yaml",
        RULES.format(name="demo_rate", value="9"),
    ),
    "changed-module": (
        "us-tx/statutes/outside.yaml",
        RULES.format(name="demo_amount", value="2"),
    ),
    "prefixed-imports": (
        "us-ny/statutes/importer.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/demo/base\n  - us-zz:not/there\nrules: []\n",
    ),
    "empty-file": ("us-ny/statutes/empty.yaml", ""),
    "unread-yaml": ("tests/fixtures/data.yaml", "pending: [1, 2]\n"),
    "yml-suffix": ("tests/fixtures/data.yml", "a: 1\n"),
}
REFUSED = {
    "imports-string": (
        "us-ny/statutes/bad.yaml",
        "format: rulespec/v1\nimports: us:policies/demo/base\n",
    ),
    "import-without-prefix": (
        "us-ny/statutes/bad.yaml",
        "format: rulespec/v1\nimports:\n  - ./peer\n",
    ),
    "list-root": ("tests/fixtures/list.yaml", "- a\n- b\n"),
    "scalar-root": ("tests/fixtures/text.yaml", "text\n"),
    "not-yaml": ("bulk/broken.yml", "a: [\n"),
}


@pytest.mark.parametrize("case", sorted(ACCEPTED))
def test_real_composer_writes_the_same_program_for_an_accepted_file(
    real_composer: Path, tmp_path: Path, case: str
):
    root = _composer_repository(tmp_path)
    code, before = _compose(real_composer, root)
    assert code == 0 and before
    relative, text = ACCEPTED[case]
    assert composer_loads(text.encode())
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    code, after = _compose(real_composer, root)

    # No ProgramSpec scope reaches the file, and the predicate accepts it:
    # the selector leaves the composition waiver unselected for it.
    assert (code, after) == (0, before)


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_real_composer_fails_every_program_for_a_refused_file(
    real_composer: Path, tmp_path: Path, case: str
):
    root = _composer_repository(tmp_path)
    assert _compose(real_composer, root)[0] == 0
    relative, text = REFUSED[case]
    # Known-bad for the rule: a file outside every scope does change the
    # result. The predicate must refuse it, so the selector selects.
    assert not composer_loads(text.encode())
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")

    code, after = _compose(real_composer, root)

    assert code != 0
    assert after == b""


def test_real_composer_reads_a_scope_target_only_by_its_checkout_path(
    real_composer: Path, tmp_path: Path
):
    root = _composer_repository(tmp_path)
    code, before = _compose(real_composer, root)
    assert code == 0
    # The module the validator resolves for the scope target changes: the
    # composer's own output does not (the engine compile reads it later),
    # which is why the scope walk, not the composer, decides this file.
    (root / "us/policies/demo/base.yaml").write_text(
        RULES.format(name="demo_rate", value="0.5")
        + "imports:\n  - us:policies/demo/extra\n",
        encoding="utf-8",
    )
    assert _compose(real_composer, root) == (0, before)

    # The file the composer itself names for "us:policies/demo/base".
    named = root / "policies/demo/base.yaml"
    named.parent.mkdir(parents=True)
    named.write_text(
        "format: rulespec/v1\nimports:\n  - us:policies/demo/extra\nrules: []\n",
        encoding="utf-8",
    )
    code, after = _compose(real_composer, root)

    assert code == 0
    assert after != before
    assert b"us:policies/demo/extra" in after


def test_real_composer_and_selector_agree_on_the_demo_repository(
    real_composer: Path, tmp_path: Path
):
    root = _composer_repository(tmp_path)
    base_tree = tmp_path / "base" / "rulespec-us"
    shutil.copytree(root, base_tree)
    waiver = "us-az/policies/demo/composition.yaml"
    read_base = scope.protected_base_tree_reader(
        base_tree, ledger=b"validate_failures: {}\n"
    )
    _, before = _compose(real_composer, root)

    outcomes = {}
    for case, (relative, text) in {**ACCEPTED, **REFUSED}.items():
        if relative.startswith(("tests/", "bulk/")):
            # A new file of an unread class forces the full audit.
            continue
        path = root / relative
        earlier = path.read_bytes() if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        try:
            selection = select_validation_waiver_scope(
                [waiver], root=root, changed_paths={relative}, base_content=read_base
            )
            outcomes[case] = (
                selection.scope == "full" or waiver in selection.paths,
                _compose(real_composer, root) != (0, before),
            )
        finally:
            if earlier is None:
                path.unlink()
            else:
                path.write_bytes(earlier)

    # Superset: every change of the composer's result is a selected waiver.
    assert all(selected or not differs for selected, differs in outcomes.values())
    assert {case for case, (_s, differs) in outcomes.items() if differs} == {
        "imports-string",
        "import-without-prefix",
    }
    assert not outcomes["added-module"][0]
    assert not outcomes["changed-module"][0]


# Every kind of new tree entry that the composer's listing of the checkout
# can meet. The composer lists by name (`rglob("*.yml")`, `rglob("*.yaml")`)
# and reads each match, so an entry matters by its name and type, not by the
# class the selector gives its path.
def _write(text: str | bytes):
    def write(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text if isinstance(text, bytes) else text.encode())

    return write


def _link(target: str):
    def link(path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(target)

    return link


_MODULE = RULES.format(name="entry_rate", value="0.5")
TREE_ENTRIES = {
    # (changed path, how to make it, whether the composer's result changes)
    "module-below-a-yaml-named-directory": (
        "us-ny/statutes/dir.yaml/m.yaml",
        _write(_MODULE),
        True,
    ),
    "document-below-a-yaml-named-directory": (
        "docs/dir.yaml/readme.md",
        _write("text\n"),
        True,
    ),
    "unread-file-below-a-yml-named-directory": (
        "tests/dir.yml/a.py",
        _write("x = 1\n"),
        True,
    ),
    "file-named-only-by-the-ending": (
        "us-ny/statutes/.yaml",
        _write("- a\n"),
        True,
    ),
    "document-tree-file-named-only-by-the-ending": (
        "docs/.yml",
        _write("- a\n"),
        True,
    ),
    "test-ending-in-another-case": (
        "us-ny/statutes/a.TEST.yaml",
        _write("- a\n"),
        True,
    ),
    "companion-ending-yml": ("us-ny/statutes/a.test.yml", _write("- a\n"), False),
    "companion": ("us-tx/statutes/outside.test.yaml", _write("- a\n"), False),
    "module-that-is-not-utf-8": (
        "us-ny/statutes/bytes.yaml",
        _write(b"format: rulespec/v1\nname: \xff\xfe\n"),
        True,
    ),
    "link-to-a-module": (
        "us-ny/statutes/link.yaml",
        _link("../../us-tx/statutes/outside.yaml"),
        False,
    ),
    "link-to-a-missing-file": (
        "us-ny/statutes/dangling.yaml",
        _link("nowhere.yaml"),
        True,
    ),
    "directory-link-loop": ("us-ny/statutes/loop", _link("."), False),
    "module-over-the-size-limit": (
        "us-ny/statutes/large.yaml",
        _write(_MODULE + "# " + "x" * scope.COMPOSER_FILE_BYTES_LIMIT + "\n"),
        False,
    ),
    "name-that-is-not-utf-8": (
        os.fsdecode(b"us-ny/statutes/\xff.yaml"),
        _write("- a\n"),
        True,
    ),
}


_LARGE = "oracle-coverage-pending.yaml"
_BREAKS_THE_LOAD = b"imports: 5\n"


def _dense(size: int, tail: bytes = b"") -> bytes:
    """A data file of exactly ``size`` bytes with entries to its last line."""

    lines = [b"entries:\n"]
    used = len(lines[0]) + len(tail)
    number = 0
    while True:
        line = b"  - {id: %08d, state: pending, note: an entry of the list}\n" % number
        if used + len(line) + 3 > size:
            break
        lines.append(line)
        used += len(line)
        number += 1
    lines.append(b"#" + b"x" * (size - used - 2) + b"\n")
    data = b"".join(lines) + tail
    assert len(data) == size and number > size // 100
    return data


def test_the_composer_file_limit_is_sixteen_mebibytes():
    assert scope.COMPOSER_FILE_BYTES_LIMIT == 16 * 1024 * 1024


def test_real_composer_and_selector_agree_on_a_dense_file_at_the_size_limit(
    real_composer: Path, tmp_path: Path, monkeypatch
):
    # The limit is where the evidence ends. A dense file of exactly the
    # limit composes the same program, and the same file with a last line
    # that breaks the composer's load fails the composition. The scope must
    # read to that last line: a parse that stops early, or that is skipped
    # for a large file, misses it.
    # This file has about 2.4 million YAML events, over the event bound
    # (`test_a_small_file_of_many_nodes_selects_every_composition`). Lift that
    # bound here: this test is about the byte limit and the last line.
    monkeypatch.setattr(scope, "COMPOSER_EVENT_LIMIT", 10**9)
    root = _composer_repository(tmp_path)
    (root / _LARGE).write_bytes(b"entries: []\n")
    base_tree = tmp_path / "base" / "rulespec-us"
    shutil.copytree(root, base_tree)
    waiver = "us-az/policies/demo/composition.yaml"
    before = _compose(real_composer, root)
    assert before[0] == 0 and before[1]

    def select():
        return select_validation_waiver_scope(
            [waiver],
            root=root,
            changed_paths={_LARGE},
            base_content=scope.protected_base_tree_reader(
                base_tree, ledger=b"validate_failures: {}\n"
            ),
        )

    (root / _LARGE).write_bytes(_dense(scope.COMPOSER_FILE_BYTES_LIMIT))
    assert _compose(real_composer, root) == before
    selection = select()
    assert selection.scope == "incremental" and waiver not in selection.paths

    (root / _LARGE).write_bytes(
        _dense(scope.COMPOSER_FILE_BYTES_LIMIT, _BREAKS_THE_LOAD)
    )
    after = _compose(real_composer, root)
    assert after[0] != 0 and after != before
    selection = select()
    assert selection.paths == (waiver,)
    assert selection.reasons[waiver] == [
        f"composer cannot load changed file as a corpus file: {_LARGE}"
    ]


def test_real_composer_indexes_a_file_at_the_work_bound_well_inside_its_timeout(
    real_composer: Path, tmp_path: Path
):
    # The work bound must keep the composer far from its 300 s timeout. The
    # file has the largest single-rule formula that the bound accepts.
    identifiers = 100
    while (
        composer_index_work(yaml.safe_load(_formula_file(identifiers + 100)))
        <= scope.COMPOSER_INDEX_WORK_LIMIT
    ):
        identifiers += 100
    root = _composer_repository(tmp_path)
    (root / _LARGE).write_bytes(b"entries: []\n")
    started = time.monotonic()
    before = _compose(real_composer, root)
    baseline = time.monotonic() - started
    (root / _LARGE).write_text(_formula_file(identifiers), encoding="utf-8")
    assert (
        composer_index_work(yaml.safe_load((root / _LARGE).read_text()))
        <= scope.COMPOSER_INDEX_WORK_LIMIT
    )

    started = time.monotonic()
    after = _compose(real_composer, root)
    extra = time.monotonic() - started - baseline

    assert after == before
    assert extra < 30, extra


def test_a_large_base_version_that_broke_the_load_selects_the_composition(
    real_composer: Path, tmp_path: Path
):
    # The base is over 1 MiB, dense, and its last line breaks the load: the
    # composer failed at the base and the head repairs it.
    root = _composer_repository(tmp_path)
    waiver = "us-az/policies/demo/composition.yaml"
    earlier = _dense(3 * 1024 * 1024, _BREAKS_THE_LOAD)
    (root / _LARGE).write_bytes(earlier)
    assert _compose(real_composer, root)[0] != 0
    (root / _LARGE).write_bytes(_dense(3 * 1024 * 1024))
    assert _compose(real_composer, root)[0] == 0

    selection = select_validation_waiver_scope(
        [waiver], root=root, changed_paths={_LARGE}, base_content=lambda path: earlier
    )

    assert selection.paths == (waiver,)
    assert selection.reasons[waiver] == [
        f"composer could not load the base version of changed file: {_LARGE}"
    ]


def test_a_base_version_over_the_size_limit_selects_the_composition(tmp_path: Path):
    root = _composer_repository(tmp_path)
    waiver = "us-az/policies/demo/composition.yaml"
    (root / _LARGE).write_bytes(b"entries: []\n")
    at_limit = b"entries: []\n#" + b"x" * (scope.COMPOSER_FILE_BYTES_LIMIT - 14) + b"\n"
    assert len(at_limit) == scope.COMPOSER_FILE_BYTES_LIMIT

    def select(earlier: bytes):
        return select_validation_waiver_scope(
            [waiver],
            root=root,
            changed_paths={_LARGE},
            base_content=lambda path: earlier,
        )

    assert select(at_limit).paths == ()
    over = select(at_limit + b"#\n")
    assert over.paths == (waiver,)
    assert over.reasons[waiver] == [
        "composer loaded a base version over "
        f"{scope.COMPOSER_FILE_BYTES_LIMIT} bytes of changed file: {_LARGE}"
    ]


@pytest.mark.parametrize("where", ["head", "base"])
@pytest.mark.parametrize("encoding", ["ascii locale", "not utf-8 bytes"])
def test_a_file_the_composer_reads_as_another_text_selects_the_composition(
    tmp_path: Path, monkeypatch, where: str, encoding: str
):
    # The composer reads with the locale's encoding; the scope reads UTF-8.
    root = _composer_repository(tmp_path)
    waiver = "us-az/policies/demo/composition.yaml"
    plain = b"entries: []\n"
    if encoding == "ascii locale":
        odd = "entries: [caf\u00e9]\n".encode()
        monkeypatch.setattr(scope.locale, "getencoding", lambda: "US-ASCII")
    else:
        odd = b"entries: [caf\xe9]\n"
    (root / _LARGE).write_bytes(odd if where == "head" else plain)

    selection = select_validation_waiver_scope(
        [waiver],
        root=root,
        changed_paths={_LARGE},
        base_content=lambda path: plain if where == "head" else odd,
    )

    assert selection.scope == "full" or waiver in selection.paths
    # The same bytes are no reason with a UTF-8 locale, when they are UTF-8.
    monkeypatch.setattr(scope.locale, "getencoding", lambda: "UTF-8")
    again = select_validation_waiver_scope(
        [waiver],
        root=root,
        changed_paths={_LARGE},
        base_content=lambda path: plain if where == "head" else odd,
    )
    assert (waiver in again.paths) is (encoding == "not utf-8 bytes")


@pytest.mark.parametrize("case", sorted(TREE_ENTRIES))
def test_real_composer_and_selector_agree_on_a_new_tree_entry(
    real_composer: Path, tmp_path: Path, case: str
):
    root = _composer_repository(tmp_path)
    base_tree = tmp_path / "base" / "rulespec-us"
    shutil.copytree(root, base_tree)
    waiver = "us-az/policies/demo/composition.yaml"
    read_base = scope.protected_base_tree_reader(
        base_tree, ledger=b"validate_failures: {}\n"
    )
    before = _compose(real_composer, root)
    assert before[0] == 0 and before[1]
    changed, make, differs = TREE_ENTRIES[case]
    try:
        make(root / changed)
    except OSError:
        pytest.skip("this filesystem cannot hold the entry")

    after = _compose(real_composer, root)
    selection = select_validation_waiver_scope(
        [waiver], root=root, changed_paths={changed}, base_content=read_base
    )

    # The table states what the pinned composer really does with the entry.
    assert (after != before) is differs, (after[0], before[0])
    selected = selection.scope == "full" or waiver in selection.paths
    assert selected or not differs, selection
    if case in {"companion-ending-yml", "companion"}:
        # The composer skips these names, and the selector knows it.
        assert not scope.composer_reads(changed)
    else:
        assert selected, selection


@pytest.mark.parametrize(
    ("path", "reads"),
    [
        ("us/statutes/a.yaml", True),
        ("tests/a.yml", True),
        ("tests/.yaml", True),
        ("docs/.YML", True),
        ("bulk/A.YAML", True),
        ("us/statutes/a.TEST.yaml", True),
        ("us/statutes/a.test.YAML", True),
        ("us/statutes/a.test.yaml", False),
        ("us/statutes/a.test.yml", False),
        ("us/statutes/.test.yaml", False),
        ("us/statutes/a.yaml.md", False),
        ("us/statutes/yaml", False),
    ],
)
def test_composer_reads_is_decided_by_the_file_name(path: str, reads: bool):
    assert scope.composer_reads(path) is reads


def test_changed_yaml_file_named_only_by_the_ending_is_a_composer_file(
    tmp_path: Path,
):
    root = _composer_repository(tmp_path)
    waiver = "us-az/policies/demo/composition.yaml"
    (root / "tests").mkdir()
    (root / "tests/.yaml").write_text("- a\n", encoding="utf-8")

    selection = select_validation_waiver_scope(
        [waiver],
        root=root,
        changed_paths={"tests/.yaml"},
        base_content=lambda path: b"a: 1\n",
    )

    assert selection.paths == (waiver,)
    assert selection.reasons[waiver] == [
        "composer cannot load changed file as a corpus file: tests/.yaml"
    ]


def test_changed_composer_file_over_the_size_limit_selects_a_composition(
    tmp_path: Path,
):
    root = _composer_repository(tmp_path)
    waiver = "us-az/policies/demo/composition.yaml"
    changed = "oracle-coverage-pending.yaml"
    text = "entries: []\n"
    earlier = text.encode()

    def select():
        return select_validation_waiver_scope(
            [waiver], root=root, changed_paths={changed}, base_content=lambda p: earlier
        )

    padding = scope.COMPOSER_FILE_BYTES_LIMIT - len(earlier) - 2
    (root / changed).write_text(text + "#" + "x" * padding + "\n", encoding="utf-8")
    assert (root / changed).stat().st_size == scope.COMPOSER_FILE_BYTES_LIMIT
    assert select().paths == ()
    (root / changed).write_text(text + "#x" + "x" * padding + "\n", encoding="utf-8")
    assert select().paths == (waiver,)
    assert select().reasons[waiver] == [
        "composer loads a changed file over "
        f"{scope.COMPOSER_FILE_BYTES_LIMIT} bytes: {changed}"
    ]


def test_the_composer_bounds_hold_for_the_base_versions_together(
    tmp_path: Path, monkeypatch
):
    # The composer loaded the base versions at the base. Base versions whose
    # load together failed or timed out failed every composition there; a
    # head that shrinks them changes every composition's result.
    root = tmp_path / "rulespec-us"
    _repository(root)
    first, second = "tests/fixtures/one.yaml", "tests/fixtures/two.yaml"
    (root / "tests/fixtures").mkdir(parents=True)
    for changed in (first, second):
        (root / changed).write_text("pending: []\n", encoding="utf-8")
    heavy = _formula_file(30).encode()
    one = composer_index_work(yaml.safe_load(heavy))
    events = scope._composer_payload(heavy)[1]
    size = len(heavy)

    def select(changed):
        return _select(root, changed, base=lambda path: heavy)

    monkeypatch.setattr(scope, "COMPOSER_INDEX_WORK_LIMIT", one + one // 2)
    assert select({first}).paths == ()
    by_work = select({first, second})
    monkeypatch.setattr(scope, "COMPOSER_INDEX_WORK_LIMIT", 10**12)
    monkeypatch.setattr(scope, "COMPOSER_FILE_BYTES_LIMIT", size + size // 2)
    assert select({first}).paths == ()
    by_bytes = select({first, second})
    monkeypatch.setattr(scope, "COMPOSER_FILE_BYTES_LIMIT", 16 * 1024 * 1024)
    monkeypatch.setattr(scope, "COMPOSER_EVENT_LIMIT", events + events // 2)
    assert select({first}).paths == ()
    by_events = select({first, second})

    for selection in (by_work, by_bytes, by_events):
        assert set(selection.paths) == {COMPOSITION, TARIFF}
    assert by_work.reasons[TARIFF][0].startswith(
        "composer index work of the base versions of changed files"
    )
    assert by_bytes.reasons[TARIFF][0].startswith(
        f"composer loaded base versions of changed files of over {size + size // 2}"
    )
    assert by_events.reasons[TARIFF][0].startswith(
        "composer parsed base versions of changed files of over "
        f"{events + events // 2} YAML events"
    )
