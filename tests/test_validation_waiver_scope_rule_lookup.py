"""A changed module of a search root selects only the waivers it can affect.

The validator reads every module of a waiver's own jurisdiction and of its
ancestor jurisdictions for the upstream placement check. That check keeps
only the (name, signature) pair of each executable rule and compares it with
the waived module's own pairs. The incremental scope used to select every
waiver below a changed module's jurisdiction. It now selects a waiver for a
changed module of a search root only when:

- the changed module is a sibling of the waived module, is above or below it,
  or is in a statute section that holds it (the validator's other scans), or
- the changed module has, or had at the base, an executable rule with a
  (name, signature) pair of the waived module, or
- the changed module was added: the validator tests whether paths that a
  waived module's text names exist, and an added module (or a directory it
  creates) changes that answer wherever it is, or
- the pairs cannot be established, or the base revision was not given.

The tests with ``_real_placement_issues`` run the validator's own check, so a
selected waiver is one whose real result changes, and the pairs this module
computes are the pairs the validator's index holds.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from axiom_encode import validation_waiver_scope as scope
from axiom_encode.harness import validator_pipeline
from axiom_encode.validation_waiver_scope import (
    _ReadSets,
    executable_rule_facts,
    select_validation_waiver_scope,
)
from tests.test_validation_waiver_scope_signed_pr import _composition, _manifest

RULE = """\
  - name: {name}
    kind: {kind}
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '{formula}'
"""


def _rules(*rules: tuple[str, str] | tuple[str, str, str]) -> str:
    body = "".join(
        RULE.format(
            name=rule[0],
            formula=rule[1],
            kind=rule[2] if len(rule) > 2 else "parameter",
        )
        for rule in rules
    )
    return (
        "format: rulespec/v1\nrules:\n" + body
        if rules
        else "format: rulespec/v1\nrules: []\n"
    )


def _write(root: Path, relative: str, text: str) -> str:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return relative


STATE = "us-az/policies/des/faa5/income/standard.yaml"
STATE_OTHER = "us-ca/statutes/1/other.yaml"
FEDERAL = "us/regulations/7-cfr/273/9.yaml"
FEDERAL_FAR = "us/statutes/26/32/a.yaml"
WAIVERS = [STATE, STATE_OTHER, FEDERAL, FEDERAL_FAR]
NEW = "us/statutes/7/2014/e.yaml"


def _repository(root: Path) -> None:
    _write(root, STATE, _rules(("gross_income_limit", "0.3"), ("az_only", "1")))
    _write(root, STATE_OTHER, _rules(("ca_rate", "0.1")))
    _write(root, FEDERAL, _rules(("net_income_limit", "0.5")))
    _write(root, FEDERAL_FAR, _rules(("earned_income_rate", "0.34")))


# Unless a test says otherwise, a changed module existed at the base with a
# rule that no waived module shares: the change is a modification. An added
# module selects every waiver of its search roots
# (test_an_added_module_selects_its_search_scope).
EARLIER = _rules(("earlier_unrelated_rule", "0.25")).encode()


def _select(
    root: Path, changed: set[str], *, base=lambda path: EARLIER, waivers=WAIVERS
):
    return select_validation_waiver_scope(
        waivers, root=root, changed_paths=changed, base_content=base
    )


def _real_placement_issues(root: Path, relative: str) -> list[str]:
    """The validator's own upstream placement check for one module."""

    validator_pipeline._rulespec_executable_index_for_roots.cache_clear()
    rules_file = (root / relative).resolve()
    payload = validator_pipeline.yaml.safe_load(rules_file.read_text())
    return validator_pipeline._find_duplicate_upstream_executable_issues(
        rules=payload["rules"], rules_file=rules_file, rulespec_dependency_roots=()
    )


def test_changed_federal_module_without_a_shared_rule_selects_no_waiver(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    before = {path: _real_placement_issues(root, path) for path in WAIVERS}
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5"), ("gross_income_limit", "9")))

    selection = _select(root, {NEW})

    # The name `gross_income_limit` is shared, the signature is not.
    assert selection.scope == "incremental"
    assert selection.paths == ()
    assert {path: _real_placement_issues(root, path) for path in WAIVERS} == before


# Known-bad: a changed module in a search root that adds a colliding rule.
def test_changed_federal_module_with_a_colliding_rule_selects_the_waiver(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    assert _real_placement_issues(root, STATE) == []
    _write(root, NEW, _rules(("gross_income_limit", "0.3")))

    selection = _select(root, {NEW})

    # The real result of the Arizona module changes, and of no other waiver.
    issues = _real_placement_issues(root, STATE)
    assert len(issues) == 1 and "gross_income_limit" in issues[0]
    assert all(_real_placement_issues(root, path) == [] for path in WAIVERS[1:])
    assert selection.paths == (STATE,)
    assert selection.reasons[STATE] == [
        "validation searches changed module with executable rule "
        f"`gross_income_limit`: {NEW}"
    ]


# Known-bad: the base version held the colliding rule and the head drops it.
def test_module_that_drops_a_colliding_rule_selects_the_waiver(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    earlier = _rules(("gross_income_limit", "0.3"))
    _write(root, NEW, earlier)
    assert len(_real_placement_issues(root, STATE)) == 1
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))
    assert _real_placement_issues(root, STATE) == []

    selection = _select(root, {NEW}, base=lambda path: earlier.encode())
    unchanged = _select(
        root, {NEW}, base=lambda path: _rules(("snap_shelter_cap", "0.4")).encode()
    )

    assert selection.paths == (STATE,)
    assert unchanged.paths == ()


def test_state_module_with_a_federal_waivers_rule_does_not_select_upward(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    added = _write(
        root,
        "us-az/policies/des/faa5/other/new.yaml",
        _rules(("net_income_limit", "0.5")),
    )

    selection = _select(root, {added})

    # A state is not a search root of a federal waiver or of another state.
    assert selection.paths == ()


def test_changed_module_without_the_base_revision_selects_its_search_scope(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))

    selection = _select(root, {NEW}, base=None)

    assert set(selection.paths) == set(WAIVERS)
    assert selection.reasons[STATE] == [f"validation searches changed module: {NEW}"]


@pytest.mark.parametrize(
    ("changed", "selected"),
    [
        # A sibling: the same directory.
        ("us/regulations/7-cfr/273/10.yaml", True),
        # Below a sibling directory: not the same directory.
        ("us/regulations/7-cfr/273/10/a.yaml", False),
        # A child fragment of the waived module.
        ("us/regulations/7-cfr/273/9/a/1.yaml", True),
        # The modules of the provisions that contain the waived module.
        ("us/regulations/7-cfr/273.yaml", True),
        ("us/regulations/7-cfr.yaml", True),
        # Another part of the same title.
        ("us/regulations/7-cfr/274/1.yaml", False),
        ("us/regulations/7-cfr/274.yaml", False),
    ],
)
def test_directory_scans_around_the_waived_module_select_by_location(
    tmp_path: Path, changed: str, selected: bool
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, changed, _rules(("unrelated", "1")))

    selection = _select(root, {changed}, waivers=[FEDERAL])

    assert (selection.paths == (FEDERAL,)) is selected
    if selected:
        assert selection.reasons[FEDERAL] == [
            f"validation searches changed module: {changed}"
        ]


@pytest.mark.parametrize(
    ("changed", "selected"),
    [
        ("us/statutes/26/32/b.yaml", True),
        ("us/statutes/26/32/c/1/A.yaml", True),
        # The module of the section contains the waived module.
        ("us/statutes/26/32.yaml", True),
        ("us/statutes/26/33.yaml", False),
        ("us/statutes/26/33/a.yaml", False),
        ("us/statutes/27/32/a.yaml", False),
    ],
)
def test_same_statute_section_selects_by_location(
    tmp_path: Path, changed: str, selected: bool
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, changed, _rules(("unrelated", "1")))

    selection = _select(root, {changed}, waivers=[FEDERAL_FAR])

    assert (selection.paths == (FEDERAL_FAR,)) is selected


def _nested(levels: int) -> bytes:
    return (
        b"format: rulespec/v1\nmodule: {x: "
        + b"[" * (levels - 2)
        + b"]" * (levels - 2)
        + b"}\nrules: []\n"
    )


_PLAIN = _rules(("unrelated_rule", "0.5")).encode()
_ALIASES = b"format: rulespec/v1\nrules: []\na: &a [x]\nb: [*a, *a]\n"
# Each member of the class "two parsers or two call depths can disagree".
NOT_PLAIN = {
    "nests over 32 levels": _nested(33),
    "nests over 32 levels (the known miss)": _nested(472),
    "nests over 32 levels (far over the recursion limit)": _nested(20000),
    "is over 4194304 bytes": _PLAIN + b"#" + b"x" * (4 * 1024 * 1024),
    "has an anchor or an alias": _ALIASES,
    "has an anchor or an alias (anchor only)": _PLAIN + b"extra: &a 1\n",
    "has two equal keys in one mapping": _PLAIN + b"rules: []\n",
    "has two equal keys in one mapping (after loading)": _PLAIN
    + b"m: {1: a, 0x1: b}\n",
    "has a mapping key that is not a scalar": _PLAIN + b"? [a]\n: 1\n",
    "has a merge key": _PLAIN + b"m:\n  <<: {a: 1}\n",
    "is not UTF-8": _PLAIN + b"# \xff\n",
    "has 2 YAML documents": _PLAIN + b"---\n" + _PLAIN,
    "has 0 YAML documents": b"",
    "has an explicit tag": _PLAIN + b"m: !!python/name:os.system x\n",
    "has an explicit tag (a standard one)": _PLAIN + b"m: !!str 1\n",
    "has a carriage return": _PLAIN.replace(b"\n", b"\r\n"),
    "starts with a byte order mark": b"\xef\xbb\xbf" + _PLAIN,
    "does not parse (ParserError)": _PLAIN + b"m: [\n",
    "does not parse (ReaderError)": _PLAIN + b"m: \x00\n",
}


def test_plain_module_bounds_are_exact():
    assert scope.plain_module_reason(_PLAIN) is None
    assert scope.plain_module_reason(_nested(32)) is None
    at_limit = _PLAIN + b"#" * (scope.PLAIN_MODULE_BYTES_LIMIT - len(_PLAIN))
    assert scope.plain_module_reason(at_limit) is None
    assert scope.plain_module_reason(at_limit + b"#") is not None
    # Far below every recursion limit, and above every real module.
    assert scope.PLAIN_MODULE_DEPTH_LIMIT == 32
    assert scope.executable_rule_facts(_PLAIN)


@pytest.mark.parametrize("reason", NOT_PLAIN)
def test_a_module_that_is_not_plain_has_no_established_pairs(reason: str):
    raw = NOT_PLAIN[reason]

    assert (
        scope.plain_module_reason(raw)
        == reason.split(" (the ")[0]
        .split(" (far")[0]
        .split(" (anchor")[0]
        .split(" (after")[0]
        .split(" (a ")[0]
    )
    assert scope.executable_rule_facts(raw) is None


@pytest.mark.parametrize("where", ["head", "base"])
@pytest.mark.parametrize("reason", NOT_PLAIN)
def test_a_changed_module_that_is_not_plain_forces_the_full_audit(
    tmp_path: Path, reason: str, where: str
):
    # Never "no pairs", and never a parse of the module by the selector at
    # all, from a module whose parse can depend on the reader or the depth.
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    odd = NOT_PLAIN[reason]
    path = root / NEW
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(odd if where == "head" else _PLAIN)

    selection = _select(
        root, {NEW}, base=lambda path: _PLAIN if where == "head" else odd
    )

    assert selection.scope == "full"
    if where == "base":
        assert selection.fallback_reason.startswith(
            "the base version of changed module "
        )


def test_no_base_revision_and_a_module_that_is_not_plain_forces_the_full_audit(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    path = root / NEW
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_nested(472))

    selection = select_validation_waiver_scope(WAIVERS, root=root, changed_paths={NEW})

    assert selection.scope == "full"
    assert selection.fallback_reason == (
        f"changed module nests over 32 levels; its validation cannot be bounded: {NEW}"
    )


def test_a_waived_module_that_is_not_plain_is_selected_for_every_searched_module(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    (root / STATE).write_bytes((root / STATE).read_bytes() + b"extra: &a 1\n")
    _write(root, NEW, _rules(("unrelated_rule", "0.5")))

    selection = _select(root, {NEW})

    assert STATE in selection.paths


def test_the_validator_has_no_fifth_directory_scan():
    # These two methods read other modules of the search roots. No code
    # calls them. A caller added later is a fifth scan, and the search rule
    # of the incremental scope must then cover it.
    source = Path(validator_pipeline.__file__).read_text(encoding="utf-8")
    for name in (
        "_build_import_advisories",
        "_check_resolved_canonical_concept_imports",
    ):
        assert source.count(name) == 1, name
        assert f"def {name}(" in source


def _failing_facts(monkeypatch, marker: str) -> None:
    """Make the index's function raise for a text that holds ``marker``."""

    original = scope._executable_rule_facts

    def facts(text, outcome):
        if marker in text:
            raise RuntimeError("stand-in for an error the index does not catch")
        return original(text, outcome)

    monkeypatch.setattr(scope, "_executable_rule_facts", facts)


def test_head_version_with_unknown_rules_selects_the_search_scope(
    tmp_path: Path, monkeypatch
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))
    _failing_facts(monkeypatch, "snap_shelter_cap")

    selection = _select(
        root, {NEW}, base=lambda path: _rules(("other", "0.5")).encode()
    )

    assert set(selection.paths) == set(WAIVERS)
    assert selection.reasons[STATE][0].startswith(
        "placement rules of changed module could not be established"
    )


def test_base_version_with_unknown_rules_selects_the_search_scope(
    tmp_path: Path, monkeypatch
):
    # The base version is plain, and the index's function fails on it only.
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))
    _failing_facts(monkeypatch, "only_at_the_base")

    selection = _select(
        root, {NEW}, base=lambda path: _rules(("only_at_the_base", "0.5")).encode()
    )

    assert selection.scope == "incremental"
    assert set(selection.paths) == set(WAIVERS)
    assert selection.reasons[STATE][0].startswith(
        "placement rules of the base version of changed module could not be established"
    )


def test_manifest_of_a_module_with_unknown_rules_selects_the_search_scope(
    tmp_path: Path, monkeypatch
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))
    manifest = _manifest(root, NEW)
    _failing_facts(monkeypatch, "snap_shelter_cap")

    selection = _select(root, {manifest})

    assert set(selection.paths) == set(WAIVERS)


def test_text_the_index_would_read_in_another_encoding_has_unknown_rules(
    monkeypatch,
):
    text = _rules(("taux", "0.5")).replace("taux", "taux_\u00e9").encode()
    assert len(executable_rule_facts(text)) == 1

    monkeypatch.setattr(scope.locale, "getencoding", lambda: "US-ASCII")

    assert executable_rule_facts(text) is None
    # An ASCII file reads the same in every encoding the index can use.
    assert len(executable_rule_facts(_rules(("taux", "0.5")).encode())) == 1


def test_checkout_below_a_statutes_directory_forces_the_full_audit(
    tmp_path: Path,
):
    # The validator finds a statute section from the absolute path of a
    # module that is not under its jurisdiction's own `statutes`. Below a
    # `statutes` directory that section can hold the whole checkout.
    root = (tmp_path / "statutes" / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))

    selection = _select(root, {NEW})

    assert selection.scope == "full"
    assert selection.fallback_reason.startswith(
        "checkout is below a directory named statutes"
    )
    assert set(selection.paths) == set(WAIVERS)


def test_an_added_module_selects_its_search_scope(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))

    selection = _select(root, {NEW}, base=lambda path: None)

    # A federal module is in the search roots of every waiver here.
    assert selection.scope == "incremental"
    assert set(selection.paths) == set(WAIVERS)
    assert selection.reasons[STATE] == [
        "changed module was added, and validation tests whether paths exist; "
        f"validation searches changed module: {NEW}"
    ]


EXISTENCE_WAIVED = "us-mi/statutes/206.30/3.yaml"
EXISTENCE_CITED = "us-mi/statutes/206/3/7.yaml"


# Known-bad: an added module that is not a sibling, not below the waived
# module, not in a section key and shares no rule changes the waived module's
# real result. The validator normalizes `206.30` to section `206` and tests
# whether the cited subsection exists.
def test_an_added_module_changes_an_existence_test_of_a_waived_module(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    content = (
        "format: rulespec/v1\nmodule:\n  summary: >-\n"
        "    Except as provided in subsection (7), the amount is zero.\n"
        "rules:\n  - name: amount\n    kind: parameter\n    dtype: Money\n"
        "    versions:\n      - effective_from: '2020-01-01'\n"
        "        formula: '0'\n"
    )
    _write(root, EXISTENCE_WAIVED, content)
    jurisdiction = root / "us-mi"

    def issues() -> list[str]:
        return validator_pipeline.find_missing_same_section_subsection_import_issues(
            content,
            rules_file=root / EXISTENCE_WAIVED,
            policy_repo_path=jurisdiction,
        )

    assert issues() == []
    _write(root, EXISTENCE_CITED, _rules())
    assert len(issues()) == 1 and "statutes/206/3/7" in issues()[0]
    waivers = [EXISTENCE_WAIVED]

    added = _select(root, {EXISTENCE_CITED}, base=lambda path: None, waivers=waivers)
    # The same path, changed while it existed at the base: no existence test
    # changes its answer, and no pair is shared.
    modified = _select(root, {EXISTENCE_CITED}, waivers=waivers)

    assert added.paths == (EXISTENCE_WAIVED,)
    assert modified.paths == ()


def test_a_nested_statutes_module_is_scanned_from_the_jurisdiction_root_too(
    tmp_path: Path,
):
    # The validator scans the section `statutes/<a>/<b>` of a module below a
    # nested `statutes` from the directory that holds it and from the
    # jurisdiction root.
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    waived = _write(
        root, "us-ca/policies/x/statutes/1/2/3.yaml", _rules(("nested", "0.1"))
    )
    changed = _write(root, "us-ca/statutes/1/2/q.yaml", _rules(("other", "0.2")))
    elsewhere = _write(root, "us-ca/statutes/1/9/q.yaml", _rules(("other", "0.2")))

    selection = _select(root, {changed}, waivers=[waived])
    unrelated = _select(root, {elsewhere}, waivers=[waived])

    assert selection.paths == (waived,)
    assert selection.reasons[waived] == [
        f"validation searches changed module: {changed}"
    ]
    assert unrelated.paths == ()


def test_waiver_without_a_module_is_selected_by_any_module_of_its_search_roots(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    gone = "us-az/policies/des/faa5/gone.yaml"
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))

    selection = _select(root, {NEW}, waivers=[gone, STATE])

    assert selection.paths == (gone,)
    assert selection.reasons[gone][0].startswith(
        "placement rules of the waived module could not be established"
    )


def test_manifest_alone_uses_the_rules_of_its_unchanged_module(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("gross_income_limit", "0.3")))
    manifest = _manifest(root, NEW)

    def never(path: str) -> bytes | None:
        raise AssertionError(path)

    selection = _select(root, {manifest}, base=never)

    assert selection.paths == (STATE,)


def test_composition_is_still_decided_after_a_search_root_module_that_matches_nothing(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    composition = "us/policies/tariff/ch01.yaml"
    _composition(root, composition)
    _write(root, NEW, _rules(("snap_shelter_cap", "0.5")))
    program = root / "programs/us/demo/fy-2026.yaml"
    program.parent.mkdir(parents=True)
    program.write_text(
        "program: us/demo\nperiod: '2026'\noutputs: [a]\n"
        "scope:\n  federal:\n    - statutes/7/2014/e\n",
        encoding="utf-8",
    )

    reached = _select(root, {NEW}, waivers=[composition, STATE])
    program.write_text(
        "program: us/demo\nperiod: '2026'\noutputs: [a]\n"
        "scope:\n  federal:\n    - policies/tariff/ch01\n",
        encoding="utf-8",
    )
    not_reached = _select(root, {NEW}, waivers=[composition, STATE])

    assert reached.paths == (composition,)
    assert reached.reasons[composition] == [
        f"a ProgramSpec scope reads changed path: {NEW}"
    ]
    assert not_reached.paths == ()


def test_partition_selection_is_its_share_of_the_whole(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, NEW, _rules(("gross_income_limit", "0.3"), ("ca_rate", "0.1")))

    whole = _select(root, {NEW})
    parts = [_select(root, {NEW}, waivers=[path]) for path in WAIVERS]

    assert set(whole.paths) == {STATE, STATE_OTHER}
    assert whole.reasons == {
        path: reasons for part in parts for path, reasons in part.reasons.items()
    }


def test_waived_module_rules_are_read_once(tmp_path: Path, monkeypatch):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    changed = {
        _write(root, f"us/statutes/7/2014/{name}.yaml", _rules((f"rule_{name}", "1")))
        for name in "abcdef"
    }
    reads: list[Path] = []
    original = _ReadSets.executable_facts

    def facts(self, module):
        if module not in self._executable_facts:
            reads.append(module)
        return original(self, module)

    monkeypatch.setattr(_ReadSets, "executable_facts", facts)

    assert _select(root, changed).paths == ()
    assert sorted(reads) == sorted(root / path for path in WAIVERS)


# The pairs this module computes are the pairs the validator's index holds.

INDEXED = {
    "two-rules": _rules(("a", "0.25"), ("b", "0.75", "derived")),
    "relation": _rules(("r", "0.4", "derived_relation")),
    "not-executable": _rules(("s", "0.4", "source_relation"), ("t", "0.6", "input")),
    "no-rules": "format: rulespec/v1\n",
    "rules-not-a-list": "format: rulespec/v1\nrules: {a: 1}\n",
    "another-format": "format: other/v1\nrules:\n"
    + RULE.format(name="x", kind="parameter", formula="1"),
    "not-a-mapping": "- a\n",
    "not-yaml": "a: [\n",
    "empty": "",
    "rule-without-a-name": "format: rulespec/v1\nrules:\n  - kind: parameter\n    versions:\n      - formula: '1'\n",
    "rule-not-a-mapping": "format: rulespec/v1\nrules:\n  - text\n  - 7\n",
    "duplicate-rule": _rules(("a", "0.25"), ("a", "0.25")),
    # The index keeps no rule whose only formula is a trivial constant.
    "trivial-formula": _rules(("a", "1"), ("b", "0")),
}


@pytest.mark.parametrize("case", sorted(INDEXED))
def test_pairs_equal_the_records_of_the_real_placement_index(tmp_path: Path, case: str):
    root = (tmp_path / "rulespec-us" / "us").resolve()
    path = root / "statutes/1/module.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(INDEXED[case], encoding="utf-8")
    validator_pipeline._rulespec_executable_index_for_roots.cache_clear()

    index = validator_pipeline._rulespec_executable_index_for_roots((str(root),))

    pairs = executable_rule_facts(path.read_bytes())
    # A file that does not parse and a file with no document are "unknown"
    # here: nothing is concluded from them. The index has no record of them.
    unknown = case in {"not-yaml", "empty"}
    assert (pairs is None) is unknown
    assert (frozenset() if unknown else pairs) == frozenset(
        (record.symbol, record.signature) for record in index
    )


def test_pairs_are_real_for_the_cases_that_must_have_some():
    assert len(executable_rule_facts(INDEXED["two-rules"].encode())) == 2
    assert len(executable_rule_facts(INDEXED["relation"].encode())) == 1
    assert executable_rule_facts(INDEXED["not-executable"].encode()) == frozenset()
    # One name with two formulas: two pairs, so a signature is not a name.
    assert len(executable_rule_facts(_rules(("a", "0.25"), ("a", "0.5")).encode())) == 2
    assert executable_rule_facts(INDEXED["trivial-formula"].encode()) == frozenset()
    assert executable_rule_facts(b"\xff") is None


# The validator's scans list `*.yaml` by name under a search root and read
# every match. A new entry that is not a plain module must not get the
# narrowed rule: it forces the full audit, or it is a module to the scans too.
@pytest.mark.parametrize(
    "changed",
    [
        "us/statutes/7/.yaml",
        "us/statutes/7/x.yml",
        "us/statutes/7/x.YAML",
        "us/statutes/7/a.test.yml",
        "us/statutes/7/.test.yaml",
        "us/statutes/7/dir.yaml/m.yaml",
        "us/statutes/7/notes.txt",
        "us/other/x.yaml",
    ],
)
def test_an_entry_that_is_not_a_plain_module_forces_the_full_audit(
    tmp_path: Path, changed: str
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    _write(root, changed, _rules(("snap_shelter_cap", "0.5")))

    assert _select(root, {changed}).scope == "full"


def test_a_link_in_a_search_root_forces_the_full_audit(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    link = root / "us/statutes/7/link.yaml"
    link.parent.mkdir(parents=True)
    link.symlink_to(root / FEDERAL)

    assert _select(root, {"us/statutes/7/link.yaml"}).scope == "full"


def test_a_test_ending_in_another_case_is_a_module_to_the_index_and_the_scope(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _repository(root)
    assert _real_placement_issues(root, STATE) == []
    changed = _write(
        root, "us/statutes/7/a.TEST.yaml", _rules(("gross_income_limit", "0.3"))
    )

    selection = _select(root, {changed})

    # The index skips only the exact ending `.test.yaml`.
    assert len(_real_placement_issues(root, STATE)) == 1
    assert selection.paths == (STATE,)


# The federal slot check: a fifth read of far modules. For a state module
# in a directory that a program's state scope holds, the validator derives
# the program's federal slots from the federal scope's import closure and
# refuses a state rule that takes a slot's name on another entity or period.
SLOT_READER = "us/statutes/7/2014/e/6.yaml"
SLOT_OTHER = "us/statutes/7/2014/e/7.yaml"
SLOT_PROGRAM = "programs/us-az/snap/fy-2026.yaml"


def _slot_rule(name: str, formula: str, period: str = "Month") -> dict:
    return {
        "name": name,
        "kind": "derived",
        "dtype": "Money",
        "entity": "Household",
        "period": period,
        "unit": "USD",
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }


def _slot_module(*rules: dict) -> str:
    return yaml.safe_dump(
        {"format": "rulespec/v1", "rules": list(rules)}, sort_keys=False
    )


def _slot_repository(root: Path, *, reader_period: str = "Month") -> None:
    _write(
        root,
        STATE,
        _slot_module(_slot_rule("snap_excess_shelter_costs", "100")),
    )
    _write(root, STATE_OTHER, _rules(("ca_rate", "0.1")))
    _write(root, FEDERAL, _rules(("net_income_limit", "0.5")))
    _write(root, FEDERAL_FAR, _rules(("earned_income_rate", "0.34")))
    _write(
        root,
        SLOT_READER,
        _slot_module(
            _slot_rule(
                "snap_shelter_deduction",
                "max(0, snap_excess_shelter_costs)",
                reader_period,
            )
        ),
    )
    _write(root, SLOT_OTHER, _slot_module(_slot_rule("federal_unrelated", "1")))
    _write(
        root,
        SLOT_PROGRAM,
        yaml.safe_dump(
            {
                "program": "us-az/snap",
                "period": "2026-01",
                "outputs": ["snap_shelter_deduction"],
                "scope": {
                    "federal": ["statutes/7/2014/e/6"],
                    "state": ["policies/des/faa5/income/standard"],
                },
            },
            sort_keys=False,
        ),
    )


def _real_slot_issues(root: Path, relative: str) -> list:
    from axiom_encode import program_slots

    program_slots._CACHE.clear()
    rules_file = (root / relative).resolve()
    # The audit's validation passes the jurisdiction's content root.
    return validator_pipeline.find_program_slot_fill_issues(
        rules_file.read_text(encoding="utf-8"), rules_file, root / "us-az"
    )


def test_a_federal_module_that_the_slot_check_reads_selects_the_state_waiver(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _slot_repository(root)
    assert _real_slot_issues(root, STATE) == []
    earlier = (root / SLOT_READER).read_bytes()
    _slot_repository(root, reader_period="Year")
    # The real check now refuses the state rule: the waived result changes.
    assert len(_real_slot_issues(root, STATE)) == 1

    selection = _select(root, {SLOT_READER}, base=lambda path: earlier)

    assert STATE in selection.paths
    assert selection.reasons[STATE] == [
        f"federal slot check reads changed module: {SLOT_READER}"
    ]
    # No other waiver reads the reader module.
    assert set(selection.paths) == {STATE}


def test_a_federal_module_outside_every_slot_closure_does_not_select(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _slot_repository(root)
    earlier = (root / SLOT_OTHER).read_bytes()
    _write(root, SLOT_OTHER, _slot_module(_slot_rule("federal_unrelated", "2")))

    selection = _select(root, {SLOT_OTHER}, base=lambda path: earlier)

    assert selection.scope == "incremental"
    assert selection.paths == ()


def test_slot_reads_that_cannot_be_established_select_every_changed_module(
    tmp_path: Path, monkeypatch
):
    root = (tmp_path / "rulespec-us").resolve()
    _slot_repository(root)
    earlier = (root / SLOT_OTHER).read_bytes()
    _write(root, SLOT_OTHER, _slot_module(_slot_rule("federal_unrelated", "2")))

    def broken(*args, **kwargs):
        raise RuntimeError("stand-in for a slot derivation error")

    monkeypatch.setattr(scope, "program_slots", broken)
    selection = _select(root, {SLOT_OTHER}, base=lambda path: earlier)

    assert set(selection.paths) == {STATE}
    assert selection.reasons[STATE][0].startswith(
        "federal slot reads of the waived module could not be established"
    )


def test_a_slot_reader_two_imports_deep_selects_the_state_waiver(tmp_path: Path):
    root = (tmp_path / "rulespec-us").resolve()
    _slot_repository(root)
    deep = "us/statutes/7/2014/e/8.yaml"
    middle = "us/statutes/7/2014/e/9.yaml"
    top = yaml.safe_load((root / SLOT_READER).read_text())
    top["imports"] = ["us:statutes/7/2014/e/9"]
    # Only the deep module reads the slot, through the chain of rules.
    top["rules"][0]["versions"][0]["formula"] = "federal_middle"
    _write(root, SLOT_READER, yaml.safe_dump(top, sort_keys=False))
    _write(
        root,
        middle,
        yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "imports": ["us:statutes/7/2014/e/8"],
                "rules": [_slot_rule("federal_middle", "federal_deep")],
            },
            sort_keys=False,
        ),
    )
    _write(
        root,
        deep,
        _slot_module(_slot_rule("federal_deep", "snap_excess_shelter_costs + 1")),
    )
    assert _real_slot_issues(root, STATE) == []
    earlier = (root / deep).read_bytes()
    _write(
        root,
        deep,
        _slot_module(
            _slot_rule("federal_deep", "snap_excess_shelter_costs + 1", "Year")
        ),
    )
    assert len(_real_slot_issues(root, STATE)) == 1

    selection = _select(root, {deep}, base=lambda path: earlier)

    assert selection.reasons[STATE] == [
        f"federal slot check reads changed module: {deep}"
    ]


def test_a_module_added_at_a_looked_up_slot_target_selects_the_state_waiver(
    tmp_path: Path,
):
    root = (tmp_path / "rulespec-us").resolve()
    _slot_repository(root)
    missing = "us/statutes/7/2014/e/10.yaml"
    top = yaml.safe_load((root / SLOT_READER).read_text())
    top["imports"] = ["us:statutes/7/2014/e/10"]
    _write(root, SLOT_READER, yaml.safe_dump(top, sort_keys=False))
    _write(
        root,
        missing,
        _slot_module(_slot_rule("federal_new", "snap_excess_shelter_costs", "Year")),
    )

    selection = _select(root, {missing}, base=lambda path: None)

    assert STATE in selection.paths
    assert any(
        reason.startswith("federal slot check reads changed module")
        for reason in selection.reasons[STATE]
    )
