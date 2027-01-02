"""Whole-tree before/after validation, executed with the real tools.

Every test builds a base tree B and a candidate tree C (named
``rulespec-us``, as both engines require), runs the real validation engine,
the real composer and the real program engine over every unit of both, and
compares. Nothing here stubs the property under test. The cases include each
class that the five security reviews of the first-version lane found in its
own scope resolver, which this design does not have.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode.program_assemble import slot_map_of
from tests.environment_assertions import hides_environment

PRIMARY = "us/statutes/1/rate.yaml"

RATE = """\
format: rulespec/v1
module:
  summary: Demo rate.
rules:
  - name: demo_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '{value}'
"""
AMOUNT = """\
format: rulespec/v1
module:
  summary: Demo amount.
imports:
  - us:statutes/1/rate
rules:
  - name: demo_amount
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: demo_income * demo_rate
"""
TN = """\
format: rulespec/v1
module:
  summary: Tennessee amount, two imports away from the primary.
imports:
  - us:statutes/1/amount
rules:
  - name: tn_amount
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: demo_amount + 1
"""
PROGRAM = """\
program: us-tn/demo
period: '2026'
outputs:
  - tn_amount
scope:
  state:
    - statutes/1/tn
"""


@pytest.fixture
def tools(real_engine, real_program_tools) -> universe.Tools:
    return universe.Tools(
        validation_engine=real_engine.binary,
        program_engine=real_program_tools.program_engine,
        composer=real_program_tools.composer,
    )


@pytest.fixture(autouse=True)
def switched_on(monkeypatch):
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)


def _write(root: Path, files: dict[str, str]) -> None:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _base_files(**overrides: str) -> dict[str, str]:
    files = {
        PRIMARY: RATE.format(value="0.25"),
        "us/statutes/1/amount.yaml": AMOUNT,
        "us-tn/statutes/1/tn.yaml": TN,
        "programs/us-tn/demo/fy-2026.yaml": PROGRAM,
    }
    files.update(overrides)
    return files


def _trees(
    tmp_path: Path, base: dict[str, str], candidate_changes: dict[str, str | None]
):
    # Equal path lengths, as the writer materializes them (``b`` and ``c``).
    b = (tmp_path / "b" / "rulespec-us").resolve()
    c = (tmp_path / "c" / "rulespec-us").resolve()
    _write(b, base)
    shutil.copytree(b, c)
    for relative, text in candidate_changes.items():
        if text is None:
            (c / relative).unlink()
        else:
            _write(c, {relative: text})
    return b, c


#: Test shorthand for "this rule may change in any way": every capability,
#: definitions from the earliest date, and the compiled fields that the
#: fixtures can change. The writer never builds this: it uses
#: ``declared_changes`` of the ``replacement_check`` report.
_ANY_CHANGE = universe.Permission(
    appear=True,
    disappear=True,
    fields=frozenset(universe.INTERFACE_ENTRY_FIELDS | {"label", "kind", "metadata"}),
    definitions_from="0001-01-01",
)


def _declare(declared) -> dict:
    """{name: Permission} from a set of names or {name: date or None}."""
    if isinstance(declared, dict):
        return {
            name: value
            if isinstance(value, universe.Permission)
            else _ANY_CHANGE
            if value is None
            else universe.Permission(definitions_from=value)
            for name, value in declared.items()
        }
    return {name: _ANY_CHANGE for name in declared}


def _validate(tools, b: Path, c: Path, declared) -> dict:
    units = universe.enumerate_units(b)
    assert universe.enumerate_units(c) == units
    base = universe.run_tree(tools, b, units)
    candidate = universe.run_tree(tools, c, units)
    return universe.compare_trees(
        base, candidate, units, primary=PRIMARY, declared=_declare(declared)
    )


def _unit(report: dict, path: str) -> dict:
    return next(item for item in report["units"] if item["path"] == path)


# --- The switch -----------------------------------------------------------------


def test_switched_off_refuses_before_reading(monkeypatch, tmp_path):
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", False)
    with pytest.raises(universe.UniverseError, match="switched off"):
        universe.enumerate_units(tmp_path / "does-not-exist")


@pytest.mark.parametrize("value", [1, "True", "true", object()])
def test_only_exact_true_switches_on(monkeypatch, value):
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", value)
    assert universe.enabled() is False


def test_only_the_writer_imports_the_module():
    import re

    src = Path(universe.__file__).resolve().parent
    pattern = re.compile(r"(import|from)[^\n]*reviewed_replacement_universe")
    importers = sorted(
        path.name
        for path in src.rglob("*.py")
        if path.name != "reviewed_replacement_universe.py"
        and pattern.search(path.read_text())
    )
    # The pin cascade reads its YAML loader and the
    # engines' import reading from here, only inside its own entry points.
    assert importers == ["cli.py", "reviewed_replacement_pin_cascade.py"]


# --- Enumeration (no resolver) ------------------------------------------------------


def test_every_module_and_program_is_a_unit(tmp_path):
    b, _c = _trees(tmp_path, _base_files(), {})
    (b / ".axiom" / "encoding-manifests").mkdir(parents=True)
    (b / ".axiom" / "encoding-manifests" / "x.yaml").write_text("{}")
    (b / "us" / "statutes" / "1" / "rate.test.yaml").write_text("[]")
    units = universe.enumerate_units(b)
    assert units.modules == (
        "us-tn/statutes/1/tn.yaml",
        "us/statutes/1/amount.yaml",
        "us/statutes/1/rate.yaml",
    )
    assert units.programs == ("programs/us-tn/demo/fy-2026.yaml",)


def test_r5_2_a_yml_program_refuses(tmp_path):
    b, _c = _trees(tmp_path, _base_files(**{"programs/us/s.yml": PROGRAM}), {})
    with pytest.raises(universe.UniverseError, match="not a .yaml ProgramSpec"):
        universe.enumerate_units(b)


@pytest.mark.parametrize(
    "name,text", [("README.md", "x"), ("notes.yaml", "a: 1"), ("t.test.yaml", "[]")]
)
def test_any_other_file_under_programs_refuses(tmp_path, name, text):
    b, _c = _trees(tmp_path, _base_files(**{f"programs/{name}": text}), {})
    with pytest.raises(universe.UniverseError):
        universe.enumerate_units(b)


def test_a_symlink_anywhere_refuses(tmp_path):
    b, _c = _trees(tmp_path, _base_files(), {})
    (b / "us" / "link.yaml").symlink_to(b / PRIMARY)
    with pytest.raises(universe.UniverseError, match="symlink"):
        universe.enumerate_units(b)


def test_a_module_of_an_unrecognized_top_directory_is_not_a_unit(tmp_path):
    b, _c = _trees(tmp_path, _base_files(**{"tools/x.yaml": "a: 1"}), {})
    assert "tools/x.yaml" not in universe.enumerate_units(b).modules


# --- Executed comparisons ---------------------------------------------------------


def test_comment_only_replacement_leaves_every_artifact_identical(tools, tmp_path):
    b, c = _trees(
        tmp_path, _base_files(), {PRIMARY: "# reviewed\n" + RATE.format(value="0.25")}
    )
    report = _validate(tools, b, c, set())
    assert report["passed"], report["refusals"]
    assert {item["status"] for item in report["units"]} == {"identical"}
    # Holding is read from the engines' artifacts: the foreign importer two
    # imports away and the Tennessee program both hold the federal primary.
    assert _unit(report, "us-tn/statutes/1/tn.yaml")["holds_primary"]
    assert _unit(report, "programs/us-tn/demo/fy-2026.yaml")["holds_primary"]


def test_declared_value_change_passes_and_names_every_holder(tools, tmp_path):
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, {"demo_rate"})
    assert report["passed"], report["refusals"]
    changed = {item["path"] for item in report["units"] if item["status"] == "changed"}
    assert changed == {
        PRIMARY,
        "us/statutes/1/amount.yaml",
        "us-tn/statutes/1/tn.yaml",
        "programs/us-tn/demo/fy-2026.yaml",
    }
    program = _unit(report, "programs/us-tn/demo/fy-2026.yaml")
    assert program["changed_primary_entries"] == ["us:statutes/1/rate#demo_rate"]


def test_undeclared_value_change_refuses_in_a_foreign_program(tools, tmp_path):
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, set())
    assert not report["passed"]
    assert any(
        "programs/us-tn/demo/fy-2026.yaml: primary entry us:statutes/1/rate#demo_rate "
        "changed undeclared" in issue
        for issue in report["refusals"]
    )


def test_interface_change_with_a_reader_refuses_even_when_declared(tools, tmp_path):
    # A parameter entry records its unit, not its dtype (Rate and Decimal
    # compile alike), so the unit is the interface the engine sees.
    changed = RATE.format(value="0.3").replace(
        "dtype: Rate", "dtype: Rate\n    unit: USD"
    )
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: changed})
    report = _validate(tools, b, c, {"demo_rate"})
    assert not report["passed"]
    assert any(
        "the interface of us:statutes/1/rate#demo_rate changed and another entry reads it"
        in issue
        for issue in report["refusals"]
    )


def test_a_dtype_change_the_engine_does_not_see_is_a_declared_value_change(
    tools, tmp_path
):
    # replacement_check (the hard preflight) still refuses the undeclared
    # interface change statically; here only what the engines compile counts.
    changed = RATE.format(value="0.3").replace("dtype: Rate", "dtype: Decimal")
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: changed})
    assert _validate(tools, b, c, {"demo_rate"})["passed"]
    assert not _validate(tools, b, c, set())["passed"]


def test_removed_export_with_a_reader_refuses(tools, tmp_path):
    removed = RATE.format(value="0.25").replace("demo_rate", "other_rate")
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: removed})
    report = _validate(tools, b, c, {"demo_rate", "other_rate"})
    assert not report["passed"]
    # The engine compiles the importer anyway: an unknown name becomes an
    # input. Its own entry changes, in its own artifact, in the foreign
    # importer's artifact and in the program's.
    for holder in (
        "us/statutes/1/amount.yaml",
        "us-tn/statutes/1/tn.yaml",
        "programs/us-tn/demo/fy-2026.yaml",
    ):
        assert any(
            issue.startswith(
                f"{holder}: entry derived:us:statutes/1/amount#demo_amount"
            )
            for issue in report["refusals"]
        ), holder


def test_r2_2_added_name_that_a_co_scoped_module_defines(tools, tmp_path):
    added = (
        RATE.format(value="0.25")
        + """\
  - name: tn_amount
    kind: parameter
    dtype: Money
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: '7'
"""
    )
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: added})
    report = _validate(tools, b, c, {"tn_amount"})
    # Whatever the engine does with the second tn_amount, the program that
    # holds both cannot stay unchanged outside the primary: refuse or a
    # regression, never a silent pass.
    program = _unit(report, "programs/us-tn/demo/fy-2026.yaml")
    assert not report["passed"] or program["status"] == "identical"
    if report["passed"]:
        pytest.fail("an added colliding name passed with the program changed")


def test_r5_1_empty_scope_program_is_validated_not_skipped(tools, tmp_path):
    empty = "program: us-tn/empty\nperiod: '2026'\noutputs:\n  - tn_amount\nscope:\n  state: []\n"
    files = _base_files(**{"programs/us-tn/empty/fy-2026.yaml": empty})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    units = universe.enumerate_units(b)
    assert "programs/us-tn/empty/fy-2026.yaml" in units.programs
    report = _validate(tools, b, c, set())
    assert not report["passed"]
    # The empty-scope program itself is composed, holds the primary and
    # refuses; the ordinary demo program's refusal alone is not enough.
    assert _unit(report, "programs/us-tn/empty/fy-2026.yaml")["holds_primary"]
    assert any(
        issue.startswith("programs/us-tn/empty/fy-2026.yaml: ")
        for issue in report["refusals"]
    ), report["refusals"]


def test_r5_3_qualified_anchor_with_a_decoy_file(tools, tmp_path):
    qualified = PROGRAM.replace("    - statutes/1/tn", "    - us-tn:statutes/1/tn")
    files = _base_files(
        **{
            "programs/us-tn/demo/fy-2026.yaml": qualified,
            # A decoy that a filesystem lookup of the qualified anchor finds.
            "us-tn/us-tn:statutes/1/tn.yaml": "format: rulespec/v1\nmodule:\n  summary: decoy\nrules: []\n",
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, set())
    assert not report["passed"]
    # The composer resolves the qualified anchor to the real module, not the
    # decoy: the program holds the primary and refuses on its own.
    assert _unit(report, "programs/us-tn/demo/fy-2026.yaml")["holds_primary"]
    assert any(
        issue.startswith("programs/us-tn/demo/fy-2026.yaml: ") and "undeclared" in issue
        for issue in report["refusals"]
    ), report["refusals"]


def test_r5_4_program_id_with_whitespace_is_still_a_unit(tools, tmp_path):
    spaced = PROGRAM.replace("program: us-tn/demo", "program: ' us-tn/demo'")
    files = _base_files(**{"programs/nz/demo/fy-2026.yaml": spaced})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    assert "programs/nz/demo/fy-2026.yaml" in universe.enumerate_units(b).programs
    report = _validate(tools, b, c, set())
    assert not report["passed"]
    # The program under nz/ is composed and refuses on its own.
    assert _unit(report, "programs/nz/demo/fy-2026.yaml")["holds_primary"]
    assert any(
        issue.startswith("programs/nz/demo/fy-2026.yaml: ")
        for issue in report["refusals"]
    ), report["refusals"]


def test_r5_5_auto_gate_program_is_composed_by_the_real_composer(tools, tmp_path):
    gated = PROGRAM + "auto_gate_outputs:\n  - tn_amount\n"
    files = _base_files(**{"programs/us-tn/demo/fy-2026.yaml": gated})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, {"demo_rate"})
    program = _unit(report, "programs/us-tn/demo/fy-2026.yaml")
    assert program["status"] in {"changed", "regression"}


def test_a_program_that_fails_on_the_base_refuses(tools, tmp_path):
    broken = PROGRAM.replace("statutes/1/tn", "statutes/1/missing")
    files = _base_files(**{"programs/us-tn/broken/fy-2026.yaml": broken})
    b, c = _trees(tmp_path, files, {PRIMARY: "# comment\n" + RATE.format(value="0.25")})
    report = _validate(tools, b, c, set())
    assert not report["passed"]
    assert (
        _unit(report, "programs/us-tn/broken/fy-2026.yaml")["status"]
        == "pre-existing-failure"
    )


def test_a_module_that_fails_identically_is_a_recorded_preexisting_failure(
    tools, tmp_path
):
    broken = "format: rulespec/v1\nmodule:\n  summary: broken\nimports:\n  - us:statutes/1/missing\nrules: []\n"
    files = _base_files(**{"us-tn/statutes/2/broken.yaml": broken})
    b, c = _trees(tmp_path, files, {PRIMARY: "# comment\n" + RATE.format(value="0.25")})
    report = _validate(tools, b, c, set())
    assert report["passed"], report["refusals"]
    unit = _unit(report, "us-tn/statutes/2/broken.yaml")
    assert unit["status"] == "pre-existing-failure"
    assert unit["base_error"] == unit["candidate_error"]
    assert "<tree>" in unit["base_error"] or "missing" in unit["base_error"]


def test_a_module_that_fails_differently_refuses(tools, tmp_path):
    reader = "format: rulespec/v1\nmodule:\n  summary: r\nimports:\n  - us:statutes/1/rate#absent\nrules: []\n"
    files = _base_files(**{"us-tn/statutes/2/reader.yaml": reader})
    b, c = _trees(
        tmp_path,
        files,
        {
            PRIMARY: RATE.format(value="0.25").replace(
                "dtype: Rate", "dtype: Rate\n    unit: nope"
            )
        },
    )
    report = _validate(tools, b, c, {"demo_rate"})
    assert not report["passed"]


def test_results_must_cover_every_unit(tools, tmp_path):
    b, _c = _trees(tmp_path, _base_files(), {})
    units = universe.enumerate_units(b)
    base = universe.run_tree(tools, b, units)
    partial = dict(base)
    partial.pop("us-tn/statutes/1/tn.yaml")
    with pytest.raises(universe.UniverseError, match="every unit"):
        universe.compare_trees(base, partial, units, primary=PRIMARY, declared={})


AMOUNT_TEST = """\
- name: amount_of_1000
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input:
    us:statutes/1/amount#input.demo_income: 1000
  output:
    us:statutes/1/amount#demo_amount: 250
"""


def _validate_with_tests(tools, engine_checkout, b, c, declared):
    report = _validate(tools, b, c, declared)
    return universe.check_companion_tests(
        engine_checkout, b, c, report, composer=tools.composer
    )


def test_companion_case_that_passes_on_the_base_and_fails_refuses(
    tools, real_engine, tmp_path
):
    files = _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    before = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/1/amount.yaml"
    )
    assert before == {
        "file_error": None,
        "file_error_sha256": None,
        "file_error_stage": None,
        "cases": {"0:amount_of_1000": "pass"},
    }
    report = _validate_with_tests(tools, real_engine.root, b, c, {"demo_rate"})
    assert not report["passed"]
    assert (
        "us/statutes/1/amount.yaml: companion case amount_of_1000 fails on C"
        in (report["refusals"])
    )


def test_companion_case_that_still_passes_is_accepted(tools, real_engine, tmp_path):
    # The rate changes only from 2027; the 2026 case keeps its value.
    later = (
        RATE.format(value="0.25")
        + "      - effective_from: '2027-01-01'\n        formula: '0.3'\n"
    )
    files = _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST})
    b, c = _trees(tmp_path, files, {PRIMARY: later})
    report = _validate_with_tests(tools, real_engine.root, b, c, {"demo_rate"})
    assert report["passed"], report["refusals"]
    unit = _unit(report, "us/statutes/1/amount.yaml")
    assert unit["tests"]["candidate"]["cases"] == {"0:amount_of_1000": "pass"}


def test_identical_units_still_run_their_tests_on_both_trees(
    tools, real_engine, tmp_path
):
    files = _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST})
    b, c = _trees(tmp_path, files, {PRIMARY: "# comment\n" + RATE.format(value="0.25")})
    report = _validate_with_tests(tools, real_engine.root, b, c, set())
    assert report["passed"], report["refusals"]
    unit = _unit(report, "us/statutes/1/amount.yaml")
    assert unit["status"] == "identical"
    assert unit["tests"]["base"]["cases"] == {"0:amount_of_1000": "pass"}
    assert unit["tests"]["candidate"]["cases"] == {"0:amount_of_1000": "pass"}


def test_a_changed_module_whose_test_cannot_run_refuses(tools, real_engine, tmp_path):
    broken_test = "- name: [unclosed\n"
    files = _base_files(**{"us/statutes/1/amount.test.yaml": broken_test})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    report = _validate_with_tests(tools, real_engine.root, b, c, {"demo_rate"})
    assert not report["passed"]
    assert any(
        issue.startswith("us/statutes/1/amount.yaml: companion")
        for issue in report["refusals"]
    ), report["refusals"]


def test_determinism_recheck_passes_for_real_engines(tools, tmp_path):
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, {"demo_rate"})
    assert universe.recheck_determinism(tools, b, c, report)["passed"]


def test_a_non_deterministic_compile_refuses(tools, tmp_path, monkeypatch):
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, {"demo_rate"})
    real = universe.compile_module

    def drifting(*args, **kwargs):
        result = real(*args, **kwargs)
        return universe.UnitResult(result.ok, result.error, "0" * 64, result.artifact)

    monkeypatch.setattr(universe, "compile_module", drifting)
    report = universe.recheck_determinism(tools, b, c, report)
    assert not report["passed"]
    assert any("second compile" in issue for issue in report["refusals"])


# --- Decision rules on exact inputs (from real compiles where possible) -----------

BROKEN_PRIMARY = """\
format: rulespec/v1
module:
  summary: Demo rate, broken.
rules:
  - name: demo_rate
    kind: not-a-kind
    versions:
      - effective_from: '2020-01-01'
        formula: '0.3'
"""


def test_a_primary_that_no_longer_compiles_refuses_with_its_importers(tools, tmp_path):
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: BROKEN_PRIMARY})
    report = _validate(tools, b, c, {"demo_rate"})
    assert not report["passed"]
    assert f"{PRIMARY} does not compile" in report["refusals"]
    assert any(
        issue.startswith("us/statutes/1/amount.yaml compiled on the base and fails")
        for issue in report["refusals"]
    )
    assert _unit(report, "us/statutes/1/amount.yaml")["status"] == "regression"


def _artifact(entries, **rest):
    program = {
        "module": {},
        "units": [],
        "relations": [],
        "parameters": [],
        "derived": entries,
    }
    program.update(rest)
    return {
        "artifact_format_version": 2,
        "program": program,
        "metadata": {"evaluation_order": []},
    }


def _result(artifact=None, error=None, digest=None):
    return universe.UnitResult(
        artifact is not None, error, digest if artifact is not None else None, artifact
    )


def test_two_different_failures_refuse():
    outcome = universe.compare_unit(
        "us-tn/x.yaml",
        "module",
        _result(error="failed to load `<tree>/a`"),
        _result(error="failed to load `<tree>/b`"),
        primary_target="us:statutes/1/rate",
        declared={},
    )
    assert outcome.status == "regression"
    assert outcome.refusals and "fails differently" in outcome.refusals[0]


def test_the_same_failure_of_a_program_refuses_and_of_a_module_does_not():
    same = dict(primary_target="us:statutes/1/rate", declared={})
    program = universe.compare_unit(
        "programs/p.yaml", "program", _result(error="e"), _result(error="e"), **same
    )
    module = universe.compare_unit(
        "us/x.yaml", "module", _result(error="e"), _result(error="e"), **same
    )
    assert program.status == module.status == "pre-existing-failure"
    assert program.refusals and module.refusals == []


def test_a_change_outside_the_entries_refuses():
    entry = {"id": "us:other#x", "name": "x", "expr": {"kind": "literal"}}
    base = _artifact([entry])
    candidate = _artifact([entry], relations=[{"name": "new_relation", "arity": 2}])
    outcome = universe.compare_unit(
        "programs/p.yaml",
        "program",
        _result(base, digest="a" * 64),
        _result(candidate, digest="b" * 64),
        primary_target="us:statutes/1/rate",
        declared={},
    )
    assert (
        "programs/p.yaml: the artifact outside its entries changed" in outcome.refusals
    )


def test_a_duplicated_entry_id_refuses():
    entry = {"id": "us:other#x", "name": "x"}
    with pytest.raises(universe.UniverseError, match="appears twice"):
        universe.split_entries(_artifact([entry, dict(entry)]), "us:statutes/1/rate")


def test_a_module_inside_a_jurisdiction_axiom_directory_is_a_unit(tmp_path):
    files = _base_files(**{"us/policies/.axiom/hidden.yaml": "rules: []\n"})
    b, _c = _trees(tmp_path, files, {})
    assert "us/policies/.axiom/hidden.yaml" in universe.enumerate_units(b).modules


@pytest.mark.parametrize("name", ["x.yml", "x.YAML", "x.Yml", "x.test.yml"])
def test_another_yaml_suffix_under_a_jurisdiction_refuses(tmp_path, name):
    b, _c = _trees(
        tmp_path, _base_files(**{f"us/statutes/9/{name}": "rules: []\n"}), {}
    )
    with pytest.raises(universe.UniverseError, match="another suffix"):
        universe.enumerate_units(b)


def _report(status):
    return {
        "refusals": [],
        "passed": True,
        "units": [
            {"path": "us/statutes/1/amount.yaml", "kind": "module", "status": status}
        ],
    }


def _fake_tests(monkeypatch, outcomes):
    calls = []

    def fake(checkout, tree, module, composer=None, owner=None):
        label = "base" if "base" in str(tree) else "candidate"
        calls.append(label)
        return outcomes[label]

    monkeypatch.setattr(universe, "run_companion_tests", fake)
    # Not a composition module: no owners to look up.
    monkeypatch.setattr(universe, "is_composition_module", lambda *a, **k: False)
    return calls


@pytest.fixture
def companion_trees(tmp_path):
    for label in ("base", "candidate"):
        path = tmp_path / label / "us" / "statutes" / "1" / "amount.test.yaml"
        path.parent.mkdir(parents=True)
        path.write_text("[]")
    return tmp_path / "base", tmp_path / "candidate"


def test_stage_refuses_a_test_that_runs_on_b_and_errors_on_c(
    monkeypatch, companion_trees
):
    b, c = companion_trees
    _fake_tests(
        monkeypatch,
        {
            "base": {
                "file_error": None,
                "file_error_sha256": None,
                "cases": {"0:x": "pass"},
            },
            "candidate": {
                "file_error": "boom",
                "file_error_sha256": "b" * 64,
                "cases": {},
            },
        },
    )
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("changed")
    )
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: companion test errors: boom"
    ]


def test_stage_refuses_pass_to_fail_and_accepts_fail_to_fail(
    monkeypatch, companion_trees
):
    b, c = companion_trees
    _fake_tests(
        monkeypatch,
        {
            "base": {
                "file_error": None,
                "file_error_sha256": None,
                "cases": {"0:x": "pass", "1:y": "fail"},
            },
            "candidate": {
                "file_error": None,
                "file_error_sha256": None,
                "cases": {"0:x": "fail", "1:y": "fail"},
            },
        },
    )
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("changed")
    )
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: companion case x fails on C"
    ]


def test_stage_requires_every_case_of_a_newly_compiling_module(
    monkeypatch, companion_trees
):
    b, c = companion_trees
    calls = _fake_tests(
        monkeypatch,
        {
            "candidate": {
                "file_error": None,
                "file_error_sha256": None,
                "cases": {"0:x": "fail"},
            }
        },
    )
    report = universe.check_companion_tests(
        Path("/engine"), b, c, _report("newly-compiles"), composer=Path("/c")
    )
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: companion case x fails on C"
    ]
    assert calls == ["candidate"]


_PASSING = {"file_error": None, "file_error_sha256": None, "cases": {"0:x": "pass"}}


@pytest.mark.parametrize(
    "status", ["identical", "changed", "pre-existing-failure", "regression"]
)
def test_stage_runs_every_test_on_both_trees(monkeypatch, companion_trees, status):
    b, c = companion_trees
    calls = _fake_tests(monkeypatch, {"base": _PASSING, "candidate": _PASSING})
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report(status)
    )
    assert sorted(calls) == ["base", "candidate"]
    assert report["refusals"] == []


def test_stage_refuses_any_outcome_change_of_an_identical_module(
    monkeypatch, companion_trees
):
    b, c = companion_trees
    failing = dict(_PASSING, cases={"0:x": "fail"})
    _fake_tests(monkeypatch, {"base": failing, "candidate": _PASSING})
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("identical")
    )
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: companion case x changed from fail to pass "
        "although the module's artifact is identical"
    ]
    # A changed module may improve: fail to pass is not a refusal there.
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("changed")
    )
    assert report["refusals"] == []


def test_stage_refuses_a_companion_test_on_one_tree_only(monkeypatch, companion_trees):
    b, c = companion_trees
    (c / "us" / "statutes" / "1" / "amount.test.yaml").unlink()
    calls = _fake_tests(monkeypatch, {})
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("identical")
    )
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: its companion test exists on one tree only"
    ]
    assert calls == []


def test_units_that_an_entry_outside_the_primary_names_must_stay():
    usd = {"name": "USD", "kind": "currency", "minor_units": 2}
    eur = {"name": "EUR", "kind": "currency", "minor_units": 2}
    entry = {"id": "us:other#x", "name": "x", "unit": "USD"}
    primary_entry = {"id": "us:statutes/1/rate#r", "name": "r", "unit": "EUR"}
    same = dict(primary_target="us:statutes/1/rate", declared=_declare({"r"}))
    # The primary's own unit may come and go.
    base = _artifact([entry, primary_entry], units=[usd, eur])
    gone = _artifact([entry], units=[usd])
    outcome = universe.compare_unit(
        "p",
        "program",
        _result(base, digest="a" * 64),
        _result(gone, digest="b" * 64),
        **same,
    )
    assert not any("outside its entries" in r for r in outcome.refusals)
    # A unit another entry names may not change.
    changed = _artifact([entry, primary_entry], units=[dict(usd, minor_units=3), eur])
    outcome = universe.compare_unit(
        "p",
        "program",
        _result(base, digest="a" * 64),
        _result(changed, digest="b" * 64),
        **same,
    )
    assert "p: the artifact outside its entries changed" in outcome.refusals


def test_a_proof_import_pin_of_the_primary_anywhere_refuses(tmp_path):
    pin = """\
format: rulespec/v1
module:
  summary: pins the primary
rules:
  - name: x
    kind: parameter
    metadata:
      proof:
        atoms:
          - kind: import
            import:
              target: us:statutes/1/rate#demo_rate
              hash: sha256:0000
    versions:
      - effective_from: '2020-01-01'
        formula: '1'
"""
    files = _base_files(**{"us-ca/statutes/9/far.yaml": pin})
    b, _c = _trees(tmp_path, files, {})
    units = universe.enumerate_units(b)
    assert universe.proof_import_pins(b, units, PRIMARY) == [
        f"us-ca/statutes/9/far.yaml pins a proof import of {PRIMARY}"
    ]
    other = pin.replace("us:statutes/1/rate#", "us:statutes/1/other#")
    (b / "us-ca/statutes/9/far.yaml").write_text(other)
    assert universe.proof_import_pins(b, units, PRIMARY) == []


def test_validation_refuses_a_pinned_primary_before_compiling(
    tools, tmp_path, monkeypatch
):
    pin = "format: rulespec/v1\nrules: []\nx:\n  - import:\n      target: us:statutes/1/rate#demo_rate\n"
    files = _base_files(**{"us-ca/statutes/9/far.yaml": pin})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    monkeypatch.setattr(
        universe, "run_tree", lambda *a, **k: pytest.fail("compiled before refusing")
    )
    checkout_tools = universe.Tools(
        tools.validation_engine,
        tools.program_engine,
        tools.composer,
        validation_engine_checkout=Path("/engine"),
    )
    with pytest.raises(universe.UniverseError, match="pins a proof import"):
        universe.validate_replacement(
            checkout_tools, b, c, primary=PRIMARY, declared={}, workers=1
        )


# --- Tool identities -------------------------------------------------------------

COMPOSE_COMMIT = "c" * 40


def _composer(tmp_path, **attestation):
    launcher = tmp_path / "axiom-compose"
    launcher.write_text("#!/bin/sh\n")
    payload = {
        "schema": universe.COMPOSER_ATTESTATION_SCHEMA,
        "commit": COMPOSE_COMMIT,
        "package_tree_sha256": "d" * 64,
    }
    payload.update(attestation)
    (tmp_path / universe.COMPOSER_ATTESTATION).write_text(json.dumps(payload))
    return launcher


def test_composer_identity_reads_its_runtime_attestation(tmp_path):
    launcher = _composer(tmp_path)
    assert universe.composer_identity(launcher, COMPOSE_COMMIT) == {
        "commit": COMPOSE_COMMIT,
        "package_tree_sha256": "d" * 64,
        "launcher_sha256": hashlib.sha256(b"#!/bin/sh\n").hexdigest(),
    }


@pytest.mark.parametrize(
    "attestation",
    [
        {"schema": "other"},
        {"commit": "e" * 40},
        {"package_tree_sha256": "x"},
        {"package_tree_sha256": None},
    ],
)
def test_composer_identity_refuses_another_composer(tmp_path, attestation):
    launcher = _composer(tmp_path, **attestation)
    with pytest.raises(universe.UniverseError, match="pinned composer"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


def test_composer_identity_needs_an_attestation(tmp_path):
    launcher = _composer(tmp_path)
    (tmp_path / universe.COMPOSER_ATTESTATION).unlink()
    with pytest.raises(universe.UniverseError, match="no runtime attestation"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


def test_composer_identity_refuses_a_symlinked_attestation(tmp_path):
    launcher = _composer(tmp_path)
    real = tmp_path / "real.json"
    (tmp_path / universe.COMPOSER_ATTESTATION).rename(real)
    (tmp_path / universe.COMPOSER_ATTESTATION).symlink_to(real)
    with pytest.raises(universe.UniverseError, match="no runtime attestation"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


def test_validation_engine_identity_needs_a_matching_receipt(tmp_path):
    binary = tmp_path / "axiom-rules-engine"
    binary.write_bytes(b"engine")
    with pytest.raises(universe.UniverseError, match="binding receipt"):
        universe.validation_engine_identity(binary)
    receipt_path = tmp_path / "axiom-rules-engine.provenance.json"
    receipt_path.write_text(
        json.dumps(
            {
                "engine_commit": "1" * 40,
                "binary_sha256": hashlib.sha256(b"x").hexdigest(),
            }
        )
    )
    with pytest.raises(universe.UniverseError, match="binding receipt"):
        universe.validation_engine_identity(binary)
    receipt_path.write_text(
        json.dumps(
            {
                "engine_commit": "1" * 40,
                "binary_sha256": hashlib.sha256(b"engine").hexdigest(),
            }
        )
    )
    assert universe.validation_engine_identity(binary) == {
        "commit": "1" * 40,
        "sha256": hashlib.sha256(b"engine").hexdigest(),
    }


def test_program_engine_identity_needs_a_full_commit(tmp_path):
    binary = tmp_path / "engine"
    binary.write_bytes(b"x")
    with pytest.raises(universe.UniverseError, match="full SHA"):
        universe.program_engine_identity(binary, "main")
    assert universe.program_engine_identity(binary, "2" * 40)["sha256"] == (
        hashlib.sha256(b"x").hexdigest()
    )


def _passed_report():
    return {
        "schema": universe.REPORT_SCHEMA,
        "primary": PRIMARY,
        "passed": True,
        "refusals": [],
        "companion_test_selection": {
            "mode": "affected",
            "test_files": 4,
            "runs": 3,
            "skipped": 1,
            "skipped_sha256": "c" * 64,
        },
        "units": [
            {
                "path": PRIMARY,
                "kind": "module",
                "status": "changed",
                "base_sha256": "1" * 64,
                "candidate_sha256": "2" * 64,
                "base_error": None,
                "candidate_error": None,
                "holds_primary": True,
                "changed_primary_entries": [],
            },
            {
                "path": "us/x.yaml",
                "kind": "module",
                "status": "identical",
                "base_sha256": "3" * 64,
                "candidate_sha256": "3" * 64,
                "base_error": None,
                "candidate_error": None,
                "holds_primary": False,
                "changed_primary_entries": [],
            },
            {
                "path": "us/y.yaml",
                "kind": "module",
                "status": "identical",
                "base_sha256": "4" * 64,
                "candidate_sha256": "4" * 64,
                "base_error": None,
                "candidate_error": None,
                "holds_primary": True,
                "changed_primary_entries": [],
            },
            {
                "path": "us/z.yaml",
                "kind": "module",
                "status": "pre-existing-failure",
                "base_sha256": None,
                "candidate_sha256": None,
                "base_error": "e",
                "candidate_error": "e",
                "holds_primary": False,
                "changed_primary_entries": [],
            },
        ],
    }


def test_binding_field_lists_holders_and_changes_but_not_the_primary():
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), identities={"a": {"b": "c"}}
    )
    field = universe.binding_field(
        _passed_report(),
        base_read_set={"sha256": "5" * 64, "count": 4},
        candidate_read_set={"sha256": "6" * 64, "count": 4},
        tools=tools,
        declared={"b", "a"},
    )
    assert [item["path"] for item in field["dependents"]] == ["us/y.yaml"]
    assert field["preexisting_failures"]["count"] == 1
    assert field["declared_names"] == ["a", "b"]
    assert field["units"] == 4
    assert field["companion_tests"] == {
        "mode": "affected",
        "runs": 3,
        "skipped": 1,
        "skipped_sha256": "c" * 64,
    }


@pytest.mark.parametrize("selection", [None, {"mode": "affected"}])
def test_a_report_without_a_test_selection_cannot_be_bound(selection):
    report = dict(_passed_report())
    if selection is None:
        del report["companion_test_selection"]
    else:
        report["companion_test_selection"] = selection
    with pytest.raises(universe.UniverseError, match="which companion tests ran"):
        universe.binding_field(
            report,
            base_read_set={"sha256": "5" * 64, "count": 4},
            candidate_read_set={"sha256": "6" * 64, "count": 4},
            tools=universe.Tools(Path("/v"), Path("/p"), Path("/c")),
            declared={},
        )


def test_a_refused_report_cannot_be_bound():
    report = dict(_passed_report(), passed=False)
    with pytest.raises(universe.UniverseError, match="refused report"):
        universe.binding_field(
            report,
            base_read_set={},
            candidate_read_set={},
            tools=universe.Tools(Path("/v"), Path("/p"), Path("/c")),
            declared={},
        )


def _wired(monkeypatch, calls):
    monkeypatch.setattr(
        universe,
        "run_tree",
        lambda tools, tree, units, workers: calls.append(("run", tree)) or {},
    )
    monkeypatch.setattr(
        universe,
        "reference_issues",
        lambda tree, units: calls.append(("scan", tree)) or [],
    )
    monkeypatch.setattr(
        universe,
        "compare_trees",
        lambda *a, **k: {"passed": True, "refusals": [], "units": []},
    )
    monkeypatch.setattr(
        universe,
        "check_companion_tests",
        lambda *a, **k: calls.append("tests") or a[-1],
    )
    monkeypatch.setattr(
        universe,
        "recheck_determinism",
        lambda *a: calls.append("recheck") or {"rechecked": True},
    )


def test_validation_runs_every_stage_in_order(tmp_path, monkeypatch):
    b, c = _trees(tmp_path, _base_files(), {PRIMARY: RATE.format(value="0.3")})
    calls = []
    _wired(monkeypatch, calls)
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), validation_engine_checkout=Path("/e")
    )
    report = universe.validate_replacement(
        tools, b, c, primary=PRIMARY, declared={}, workers=1
    )
    assert report == {"rechecked": True}
    assert calls == [
        ("scan", b),
        ("scan", c),
        ("run", b),
        ("run", c),
        "tests",
        "recheck",
    ]


def test_validation_refuses_trees_with_other_units(tmp_path, monkeypatch):
    b, c = _trees(
        tmp_path, _base_files(), {"us-tn/statutes/9/extra.yaml": "rules: []\n"}
    )
    calls = []
    _wired(monkeypatch, calls)
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), validation_engine_checkout=Path("/e")
    )
    with pytest.raises(universe.UniverseError, match="other units"):
        universe.validate_replacement(
            tools, b, c, primary=PRIMARY, declared={}, workers=1
        )
    assert calls == []


ASSEMBLED = "# GENERATED by `axiom-encode programs assemble` from slot map schema v3.\n"


@pytest.mark.parametrize("place", ["base", "candidate"])
@pytest.mark.parametrize("sign", ["first line", "request"])
def test_validation_stops_at_an_assembled_program_before_anything_runs(
    tmp_path, monkeypatch, sign, place
):
    trees = _trees(tmp_path, _base_files(), {PRIMARY: RATE.format(value="0.3")})
    tree = dict(zip(("base", "candidate"), trees))[place]
    *_, program = universe.enumerate_units(tree).programs
    if sign == "first line":
        (tree / program).write_text(ASSEMBLED + (tree / program).read_text())
    else:
        request = tree / slot_map_of(program)
        request.parent.mkdir(parents=True)
        request.write_text("program: x\n")
    calls = []
    _wired(monkeypatch, calls)
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), validation_engine_checkout=Path("/e")
    )
    with pytest.raises(universe.UniverseError) as stop:
        universe.validate_replacement(
            tools, *trees, primary=PRIMARY, declared={}, workers=1
        )
    assert str(stop.value).startswith(f"{program} was written by")
    assert calls == []


def test_validation_needs_the_engine_checkout(tmp_path):
    b, c = _trees(tmp_path, _base_files(), {})
    tools = universe.Tools(Path("/v"), Path("/p"), Path("/c"))
    with pytest.raises(universe.UniverseError, match="checkout is not bound"):
        universe.validate_replacement(
            tools, b, c, primary=PRIMARY, declared={}, workers=1
        )


# --- Review round 1 of #2424 ------------------------------------------------------

HIDDEN = """\
format: rulespec/v1
module:
  summary: A module inside a .axiom directory that reads the primary.
imports:
  - us:statutes/1/rate
rules:
  - name: hidden_rate
    kind: derived
    entity: Person
    dtype: Rate
    period: Year
    versions:
      - effective_from: '2020-01-01'
        formula: demo_rate
"""
HIDDEN_TEST = """\
- name: hidden_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input: {}
  output:
    us:policies/.axiom/hidden#hidden_rate: 0.25
"""


def _validate_all(tools, real_engine, b, c, declared):
    report = _validate(tools, b, c, declared)
    return universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )


def test_finding_1_a_module_under_axiom_is_compiled_and_tested(
    tools, real_engine, tmp_path
):
    files = _base_files(
        **{
            "us/policies/.axiom/hidden.yaml": HIDDEN,
            "us/policies/.axiom/hidden.test.yaml": HIDDEN_TEST,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    report = _validate_all(tools, real_engine, b, c, {"demo_rate": "2020-01-01"})
    assert _unit(report, "us/policies/.axiom/hidden.yaml")["status"] == "changed"
    assert (
        "us/policies/.axiom/hidden.yaml: companion case hidden_case fails on C"
        in report["refusals"]
    )


INPUT_PRIMARY = """\
format: rulespec/v1
module:
  summary: Declares an input.
inputs:
  - name: income
    entity: {entity}
    dtype: Money
    period: Year
    unit: USD
rules:
  - name: demo_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '0.25'
"""
DOUBLED = """\
format: rulespec/v1
module:
  summary: Reads the primary's input declaration only.
imports:
  - us:statutes/1/rate
rules:
  - name: doubled
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: income * 2
"""
DOUBLED_TEST = """\
- name: doubled_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input:
    us:statutes/1/doubled#input.income: 100
  output:
    us:statutes/1/doubled#doubled: 200
"""


def test_finding_2_equal_artifacts_still_run_the_selected_tests(
    tools, real_engine, tmp_path
):
    files = _base_files(
        **{
            PRIMARY: INPUT_PRIMARY.format(entity="Person"),
            "us/statutes/1/doubled.yaml": DOUBLED,
            "us/statutes/1/doubled.test.yaml": DOUBLED_TEST,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: INPUT_PRIMARY.format(entity="Household")})
    before = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/1/doubled.yaml"
    )
    assert before["cases"] == {"0:doubled_case": "pass"}, before
    report = _validate_all(tools, real_engine, b, c, {"income": None})
    unit = _unit(report, "us/statutes/1/doubled.yaml")
    assert unit["status"] == "identical"
    assert unit["tests"]["base"]["cases"] == {"0:doubled_case": "pass"}
    assert not report["passed"]
    assert any(
        r.startswith("us/statutes/1/doubled.yaml: companion")
        for r in report["refusals"]
    )


UNNAMED_TEST = """\
- period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input:
    us:statutes/1/amount#input.demo_income: 1000
  output:
    us:statutes/1/amount#demo_amount: 250
"""


def test_finding_3_an_unnamed_failing_case_refuses(tools, real_engine, tmp_path):
    files = _base_files(**{"us/statutes/1/amount.test.yaml": UNNAMED_TEST})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    report = _validate_all(tools, real_engine, b, c, {"demo_rate": "2020-01-01"})
    assert (
        "us/statutes/1/amount.yaml: companion case case_0 fails on C"
        in report["refusals"]
    )


def test_finding_3_duplicate_case_names_refuse(tools, real_engine, tmp_path):
    named = UNNAMED_TEST.replace("- period:", "- name: same\n  period:")
    files = _base_files(**{"us/statutes/1/amount.test.yaml": named + named})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    report = _validate_all(tools, real_engine, b, c, set())
    assert any("duplicate case names" in r for r in report["refusals"]), report[
        "refusals"
    ]


BENEFIT = """\
format: rulespec/v1
module:
  summary: Benefit.
rules:
  - name: benefit
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    versions:
      - effective_from: '2020-01-01'
        formula: '1'
{extra}"""
BENEFIT_PROGRAM = """\
program: us/benefit
period: '2026'
outputs:
  - benefit
scope:
  federal:
    - statutes/1/rate
"""


def test_finding_7_a_change_before_its_declared_date_refuses(tools, tmp_path):
    later = "      - effective_from: '2026-01-01'\n        formula: '2'\n"
    files = {
        PRIMARY: BENEFIT.format(extra=""),
        "programs/us/benefit/fy-2026.yaml": BENEFIT_PROGRAM,
    }
    b, c = _trees(tmp_path, files, {PRIMARY: BENEFIT.format(extra=later)})
    report = _validate(tools, b, c, {"benefit": "2026-01-01"})
    # The validation engine keeps the dates: the module itself is fine.
    assert not any(r.startswith(f"{PRIMARY}:") for r in report["refusals"])
    # The program engine drops the lone open-ended version on the base, so
    # the base applies 1 at every date and the candidate has no definition
    # before 2020: behaviour before the declared date changed.
    assert any(
        r.startswith("programs/us/benefit/fy-2026.yaml:")
        and "before its declared effective date 2026-01-01" in r
        for r in report["refusals"]
    ), report["refusals"]


def test_timelines_compare_only_before_the_date():
    def entry(versions=None, expr="1"):
        value = {"expr": {"v": expr}}
        if versions is not None:
            value["versions"] = [
                {"effective_from": start, "expr": {"v": v}} for start, v in versions
            ]
        return value

    open_ended = universe._timeline(entry())
    dated = universe._timeline(entry([("2020-01-01", "1"), ("2026-01-01", "2")]))
    same_start = universe._timeline(entry([("2020-01-01", "1")]))
    assert universe._before(dated, "2026-01-01") == universe._before(
        same_start, "2026-01-01"
    )
    assert universe._before(open_ended, "2026-01-01") != universe._before(
        dated, "2026-01-01"
    )
    assert universe._before(dated, "2020-01-01") == []


def test_finding_8_a_program_that_fails_only_on_the_base_refuses(tools, tmp_path):
    broken = "format: rulespec/v1\nmodule:\n  summary: x\nrules:\n  - name: demo_rate\n    kind: not-a-kind\n"
    files = _base_files(**{PRIMARY: broken})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25")})
    report = _validate(tools, b, c, {"demo_rate": None})
    program = _unit(report, "programs/us-tn/demo/fy-2026.yaml")
    assert program["status"] == "newly-compiles"
    assert any(
        r.startswith("program programs/us-tn/demo/fy-2026.yaml fails on the base")
        for r in report["refusals"]
    )


DECOY = """\
format: rulespec/v1
module:
  summary: Outside the tree.
rules:
  - name: ext_value
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '0.5'
"""
BRIDGE = """\
format: rulespec/v1
module:
  summary: Imports a module that the tree does not hold.
imports:
  - us-tn:policies/ext
rules: []
"""


def _decoy_layout(tmp_path):
    files = _base_files(**{"us-tn/statutes/1/tn.yaml": TN + "  # bridge below\n"})
    files["us-tn/statutes/1/bridge.yaml"] = BRIDGE
    files["programs/us-tn/bridge/fy-2026.yaml"] = PROGRAM.replace(
        "us-tn/demo", "us-tn/bridge"
    ).replace("statutes/1/tn", "statutes/1/bridge")
    b, c = _trees(tmp_path, files, {})
    decoy = tmp_path / "rulespec-us-tn" / "policies"
    decoy.mkdir(parents=True)
    (decoy / "ext.yaml").write_text(DECOY)
    return b, c


def test_finding_5_a_decoy_rule_repository_beside_the_tree_refuses(tools, tmp_path):
    b, _c = _decoy_layout(tmp_path)
    units = universe.enumerate_units(b)
    assert "us-tn" in universe.import_prefixes(b, units)
    with pytest.raises(
        universe.UniverseError, match="could be read as a rule repository"
    ):
        universe.run_tree(tools, b, units)


def test_finding_5_the_engine_reads_the_decoy_and_the_artifact_check_catches_it(
    tools, tmp_path, monkeypatch
):
    b, _c = _decoy_layout(tmp_path)
    units = universe.enumerate_units(b)
    # Without the layout check, the pinned program engine does read the
    # decoy; the origin check of every artifact refuses it.
    monkeypatch.setattr(universe, "isolation_issues", lambda *a, **k: [])
    with pytest.raises(
        universe.UniverseError, match="from outside the tree: us-tn:policies/ext"
    ):
        universe.run_tree(tools, b, units)


def test_isolation_ignores_names_that_no_import_can_reach(tmp_path):
    b, _c = _trees(tmp_path, _base_files(), {})
    (tmp_path / "rulespec-selector-123").mkdir()
    units = universe.enumerate_units(b)
    assert universe.isolation_issues(b, universe.import_prefixes(b, units)) == []
    assert universe.isolation_issues(b, None) != []


def test_isolation_refuses_a_crowded_parent(tmp_path):
    b, _c = _trees(tmp_path, _base_files(), {})
    (b.parent / "stray").mkdir()
    assert any("holds more than" in i for i in universe.isolation_issues(b, set()))


def test_isolation_refuses_an_ancestor_named_like_a_repository(tmp_path):
    root = tmp_path / "rulespec-us-old"
    b, _c = _trees(root, _base_files(), {})
    assert any(
        "named like a rule repository" in i for i in universe.isolation_issues(b, set())
    )


def test_failures_compare_the_full_diagnostic():
    first = universe.UnitResult(False, "e", None, error_sha256="1" * 64)
    second = universe.UnitResult(False, "e", None, error_sha256="2" * 64)
    outcome = universe.compare_unit(
        "us/x.yaml", "module", first, second, primary_target="us:p", declared={}
    )
    assert outcome.status == "regression"


def test_a_dated_change_may_alter_only_the_definitions():
    def artifact(unit):
        entry = {
            "id": "us:statutes/1/rate#r",
            "name": "r",
            "unit": unit,
            "versions": [{"effective_from": "2026-01-01", "values": {"0": 1}}],
        }
        return _artifact([], parameters=[entry])

    outcome = universe.compare_unit(
        "us/statutes/1/rate.yaml",
        "module",
        _result(artifact("USD"), digest="a" * 64),
        _result(artifact("EUR"), digest="b" * 64),
        primary_target="us:statutes/1/rate",
        declared={"r": universe.Permission(definitions_from="2027-01-01")},
    )
    assert any("changed more than its definitions" in r for r in outcome.refusals)


def test_composed_program_rules_are_keyed_by_their_own_names():
    artifact = _artifact(
        [{"name": "a", "expr": {"v": 1}}, {"name": "b", "expr": {"v": 2}}]
    )
    _primary, other, _rest = universe.split_entries(artifact, "us:statutes/1/rate")
    assert set(other) == {
        "derived:<composition>#a",
        "derived:<composition>#b",
    }
    with pytest.raises(universe.UniverseError, match="no name"):
        universe.split_entries(_artifact([{"expr": {}}]), "us:statutes/1/rate")


# --- Review round 2 of #2424 ------------------------------------------------------
#
# Trusted inputs (design section 4.0): before any tool runs, every file that a
# tool can read must be a module unit of the tree. The tests below place decoy
# files at every escape target and check, with the real tools, that a tree is
# either refused by the scan or validated without reading a decoy.

DECOY_MARKER = "decoy_marker_value"
SHARED = """\
format: rulespec/v1
module:
  summary: In-tree shared module.
rules:
  - name: shared_value
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '1'
"""
OUTSIDE = """\
format: rulespec/v1
module:
  summary: A file outside the tree.
rules:
  - name: shared_value
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '1'
  - name: {marker}
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '99'
"""
READER = """\
format: rulespec/v1
module:
  summary: A bridge the program scopes.
{reference}rules:
  - name: reader_value
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '2'
"""
READER_PROGRAM = """\
program: us/reader
period: '2026'
outputs:
  - reader_value
scope:
  federal:
    - statutes/1/reader
"""


def _reader_files(reference: str) -> dict[str, str]:
    return _base_files(
        **{
            "us/policies/shared.yaml": SHARED,
            "us/statutes/1/reader.yaml": READER.format(reference=reference),
            "programs/us/reader/fy-2026.yaml": READER_PROGRAM,
        }
    )


def _place_decoys(tmp_path: Path) -> dict[str, Path]:
    """Decoy files at every escape target the forms below can name."""
    text = OUTSIDE.format(marker=DECOY_MARKER)
    targets = {
        # an absolute path in a directory named like the repository
        "cache": tmp_path / "cache" / "rulespec-us" / "us" / "policies" / "shared.yaml",
        # an absolute path in no repository (entries get no id)
        "unbound": tmp_path / "unbound.yaml",
        # where five ``..`` from us/statutes/1/ escape the tree and its
        # isolated parent
        "escape": tmp_path / "decoy.yaml",
    }
    for path in targets.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return targets


def _artifacts_text(results: dict) -> str:
    return json.dumps(
        {path: result.artifact for path, result in results.items() if result.ok},
        sort_keys=True,
    )


def test_r2_2_absolute_extends_is_read_by_the_engine_and_refused_by_the_scan(
    tools, tmp_path
):
    targets = _place_decoys(tmp_path)
    reference = f"extends: {targets['cache']}\n"
    b, c = _trees(tmp_path, _reader_files(reference), {})
    units = universe.enumerate_units(b)
    # The hazard is real: the program engine follows the absolute path and
    # the entries carry the in-tree module's id, so the origin check accepts
    # them; the engine-closure cross-check (review round 6) catches them.
    with pytest.raises(
        universe.UniverseError,
        match="outside the import closure the lane computed: us/policies/shared.yaml",
    ):
        universe.run_tree(tools, b, units)
    # The scan refuses the tree before any tool runs.
    assert any(
        "us/statutes/1/reader.yaml: declares an extends key" == p
        for p in universe.reference_issues(b, units)
    )


def test_r2_2_absolute_extends_without_a_repository_has_no_origin_and_refuses(
    tools, tmp_path
):
    targets = _place_decoys(tmp_path)
    b, _c = _trees(tmp_path, _reader_files(f"extends: {targets['unbound']}\n"), {})
    units = universe.enumerate_units(b)
    # Runtime evidence, independent of the scan: entries without an id that
    # are not the composed program's own rules refuse.
    with pytest.raises(universe.UniverseError, match=f"<no origin>#{DECOY_MARKER}"):
        universe.run_tree(tools, b, units)
    assert universe.reference_issues(b, units)


def test_r2_1_a_manifest_read_through_extends_breaks_after_installation(
    tools, tmp_path
):
    # The reviewer's input: an owner manifest that parses as RuleSpec, read by
    # a bridge through ``extends``. It compiles while the old manifest is in
    # the tree and fails once installation replaces it.
    manifest = ".axiom/encoding-manifests/us/statutes/1/rate.json"
    owner = (
        '{"format":"rulespec/v1","rules":[],'
        '"applied_files":[{"path":"us/statutes/1/rate.yaml"}]}\n'
    )
    reference = f"extends: ../../../{manifest}\n"
    files = _reader_files(reference)
    files[manifest] = owner
    b, c = _trees(tmp_path, files, {})
    units = universe.enumerate_units(b)
    program = "programs/us/reader/fy-2026.yaml"
    assert universe.run_tree(tools, b, units)[program].ok
    (c / manifest).write_text('{"signed": "manifest without the discriminator"}\n')
    after = universe.run_tree(tools, c, units)[program]
    assert not after.ok
    # The scan refuses the reference on the tree as validated.
    assert "us/statutes/1/reader.yaml: declares an extends key" in (
        universe.reference_issues(b, units)
    )


def test_r2_1_an_import_into_an_owner_manifest_directory_refuses(tmp_path):
    hidden = "us/.axiom/encoding-manifests/statutes/1/rate.yaml"
    files = _reader_files(
        "imports:\n  - us:.axiom/encoding-manifests/statutes/1/rate\n"
    )
    files[hidden] = SHARED
    b, _c = _trees(tmp_path, files, {})
    units = universe.enumerate_units(b)
    assert hidden in units.modules
    assert any(
        "reads an owner-manifest directory" in p
        for p in universe.reference_issues(b, units)
    )


# Every reference form the scan must decide, by where it is written.
_FORMS = {
    "canonical in tree": ("imports", "us:policies/shared"),
    "canonical with fragment": ("imports", "us:policies/shared#shared_value"),
    "canonical missing": ("imports", "us:policies/missing"),
    "canonical with suffix": ("imports", "us:policies/shared.yaml"),
    "canonical escaping": ("imports", "us:policies/../../../../decoy"),
    "canonical non-module file": ("imports", "us:policies/notes"),
    "canonical into manifests": (
        "imports",
        "us:.axiom/encoding-manifests/statutes/1/rate",
    ),
    "relative in tree": ("imports", "../../policies/shared"),
    "relative escaping": ("imports", "../../../../../decoy"),
    "absolute": ("imports", "{cache}"),
    "home": ("imports", "~/decoy"),
    "environment": ("imports", "$HOME/decoy"),
    "url": ("imports", "https://example.org/rulespec-us/us/policies/shared.yaml"),
    "whitespace": ("imports", " us:policies/shared"),
    "extends in tree": ("extends", "../../policies/shared.yaml"),
    "extends escaping": ("extends", "../../../../../decoy.yaml"),
    "extends absolute": ("extends", "{cache}"),
    "extends into manifests": (
        "extends",
        "../../../.axiom/encoding-manifests/us/statutes/1/rate.json",
    ),
}
_VALID_FORMS = frozenset({"canonical in tree", "canonical with fragment"})
_PLACES = ("module", "non-module yaml", "program anchor", "test reference")


def _inject(files: dict, place: str, key: str, value: str) -> bool:
    """Write one reference form at one place; False when it cannot go there."""
    if place == "module":
        reference = (
            f"imports:\n  - '{value}'\n"
            if key == "imports"
            else f"extends: '{value}'\n"
        )
        files["us/statutes/1/reader.yaml"] = READER.format(reference=reference)
    elif place == "non-module yaml":
        files["bulk/worklist.yaml"] = (
            f"imports:\n  - '{value}'\n"
            if key == "imports"
            else f"extends: '{value}'\n"
        )
    elif place == "program anchor":
        if key != "imports" or ":" not in value or value.startswith(("http", "$", "~")):
            return False
        files["programs/us/reader/fy-2026.yaml"] = READER_PROGRAM.replace(
            "    - statutes/1/reader", f"    - statutes/1/reader\n    - '{value}'"
        )
    else:
        if key != "imports":
            return False
        reference = value if "#" in value else value + "#shared_value"
        files["us/statutes/1/reader.test.yaml"] = (
            "- name: reads\n  period: '2026'\n  input:\n"
            f"    '{reference}': 1\n  output:\n"
            "    us:statutes/1/reader#reader_value: 2\n"
        )
    return True


def test_trusted_inputs_generator_refuses_or_validates_without_a_decoy(
    tools, real_engine, tmp_path
):
    """Random small trees with one injected reference form each.

    The scan must refuse every form but an exact canonical reference to a
    module of the tree; a tree it accepts is validated with the real tools
    on both trees, and no artifact or test outcome may contain decoy
    content (decoys stand at every escape target, in a non-module file of
    the tree and in an owner-manifest directory).
    """
    import random

    rng = random.Random(20261202)
    examples = [(form, place) for form in _FORMS for place in _PLACES]
    rng.shuffle(examples)
    validated = refused = 0
    for index, (form, place) in enumerate(examples[:48]):
        root = tmp_path / f"t{index}"
        targets = _place_decoys(root)
        key, value = _FORMS[form]
        value = value.format(cache=targets["cache"])
        files = _reader_files("")
        files["us/policies/notes.md"] = f"{DECOY_MARKER}\n"
        # In-tree files no reference may reach: a module inside an owner-
        # manifest directory (a bound unit, compiled on its own under another
        # marker) and an owner manifest that parses as RuleSpec.
        files["us/.axiom/encoding-manifests/statutes/1/rate.yaml"] = OUTSIDE.format(
            marker="manifest_directory_module"
        )
        files[".axiom/encoding-manifests/us/statutes/1/rate.json"] = json.dumps(
            {
                "format": "rulespec/v1",
                "rules": [
                    {
                        "name": DECOY_MARKER,
                        "kind": "parameter",
                        "dtype": "Rate",
                        "versions": [{"effective_from": "2020-01-01", "formula": "9"}],
                    }
                ],
            }
        )
        if not _inject(files, place, key, value):
            continue
        b, c = _trees(root, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
        units = universe.enumerate_units(b)
        problems = universe.reference_issues(b, units) + universe.reference_issues(
            c, units
        )
        if form not in _VALID_FORMS:
            assert problems, (form, place)
            refused += 1
            continue
        assert problems == [], (form, place, problems)
        base = universe.run_tree(tools, b, units)
        candidate = universe.run_tree(tools, c, units)
        report = universe.compare_trees(
            base, candidate, units, primary=PRIMARY, declared={}
        )
        report = universe.check_companion_tests(
            real_engine.root, b, c, report, composer=tools.composer
        )
        text = _artifacts_text(base) + _artifacts_text(candidate) + json.dumps(report)
        assert DECOY_MARKER not in text, (form, place)
        reader = _artifacts_text(
            {k: v for k, v in base.items() if not k.startswith("us/.axiom/")}
        )
        assert "manifest_directory_module" not in reader, (form, place)
        assert report["passed"], (form, place, report["refusals"])
        validated += 1
    assert validated >= 2 and refused >= 20, (validated, refused)


def test_the_scan_refuses_rule_repository_names_inside_the_tree(tmp_path):
    files = _base_files(**{"us/statutes/rulespec-us/statutes/1/rate.yaml": SHARED})
    b, _c = _trees(tmp_path, files, {})
    units = universe.enumerate_units(b)
    assert any(
        "named like a rule repository" in p for p in universe.reference_issues(b, units)
    )


def test_the_scan_refuses_a_reference_shadowed_at_the_tree_root(tmp_path):
    # The program engine tries ``rulespec-us`` as a standalone repository
    # first: statutes/1/rate.yaml at the tree root would stand in for the
    # module us/statutes/1/rate.yaml.
    files = _base_files(**{"statutes/1/rate.yaml": SHARED})
    b, _c = _trees(tmp_path, files, {})
    units = universe.enumerate_units(b)
    assert any("is shadowed by" in p for p in universe.reference_issues(b, units))


def test_the_scan_refuses_duplicated_top_level_keys_and_test_keys(tmp_path):
    files = _base_files(
        **{
            "bulk/x.yaml": "imports: []\nimports:\n  - us:statutes/1/rate\n",
            "us/statutes/1/amount.test.yaml": (
                "- name: a\n  input:\n    us:statutes/1/amount#input.demo_income: 1\n"
                "    us:statutes/1/amount#input.demo_income: 2\n"
            ),
            "bulk/nested.yaml": "a:\n  b: 1\n  b: 2\n",
        }
    )
    b, _c = _trees(tmp_path, files, {})
    problems = universe.reference_issues(b, universe.enumerate_units(b))
    assert "bulk/x.yaml: duplicated key 'imports'" in problems
    assert any(
        p.startswith("us/statutes/1/amount.test.yaml: duplicated key") for p in problems
    )
    assert not any(p.startswith("bulk/nested.yaml") for p in problems)


def test_the_scan_accepts_the_fixture_tree(tmp_path):
    files = _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST})
    b, _c = _trees(tmp_path, files, {})
    assert universe.reference_issues(b, universe.enumerate_units(b)) == []


def test_validation_scans_both_trees_before_any_tool_runs(tmp_path, monkeypatch):
    b, c = _trees(tmp_path, _base_files(), {"bulk/x.yaml": "extends: /etc/hosts\n"})
    monkeypatch.setattr(
        universe, "run_tree", lambda *a, **k: pytest.fail("compiled before the scan")
    )
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), validation_engine_checkout=Path("/e")
    )
    with pytest.raises(universe.UniverseError, match="candidate tree has references"):
        universe.validate_replacement(
            tools, b, c, primary=PRIMARY, declared={}, workers=1
        )


# Finding 3: a test of an unrelated module reads an input through a bridge.

P_WITH_INPUT = """\
format: rulespec/v1
module:
  summary: The primary, now declaring an income input.
inputs:
  - name: income
    entity: Person
    dtype: Money
    period: Year
    unit: USD
rules:
  - name: demo_rate
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '0.25'
"""
Q_INPUT = """\
format: rulespec/v1
module:
  summary: Q declares income.
inputs:
  - name: income
    entity: Person
    dtype: Money
    period: Year
    unit: USD
rules: []
"""
BRIDGE_PQ = """\
format: rulespec/v1
module:
  summary: Imports the primary and Q.
imports:
  - us:statutes/1/rate
  - us:statutes/1/q
rules: []
"""
X_MODULE = """\
format: rulespec/v1
module:
  summary: Independent of everything.
rules:
  - name: p
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '1'
"""
X_TEST = """\
- name: x_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input:
    us:statutes/1/bridge#input.income: 100
  output:
    us:statutes/9/x#p: 1
"""


def test_r2_3_a_test_reading_an_input_through_a_bridge_is_run_and_refuses(
    tools, real_engine, tmp_path
):
    files = _base_files(
        **{
            "us/statutes/1/q.yaml": Q_INPUT,
            "us/statutes/1/bridge.yaml": BRIDGE_PQ,
            "us/statutes/9/x.yaml": X_MODULE,
            "us/statutes/9/x.test.yaml": X_TEST,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: P_WITH_INPUT})
    report = _validate(tools, b, c, {"demo_rate"})
    assert _unit(report, "us/statutes/9/x.yaml")["status"] == "identical"
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    tests = _unit(report, "us/statutes/9/x.yaml")["tests"]
    assert tests["base"]["cases"] == {"0:x_case": "pass"}, tests
    assert not report["passed"]
    assert any(
        r.startswith("us/statutes/9/x.yaml: companion") for r in report["refusals"]
    ), report["refusals"]


def test_r2_3_worker_processes_give_the_inline_outcomes(tools, real_engine, tmp_path):
    files = _base_files(
        **{
            "us/statutes/1/q.yaml": Q_INPUT,
            "us/statutes/1/bridge.yaml": BRIDGE_PQ,
            "us/statutes/9/x.yaml": X_MODULE,
            "us/statutes/9/x.test.yaml": X_TEST,
            "us/statutes/1/amount.test.yaml": AMOUNT_TEST,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: P_WITH_INPUT})
    report = _validate(tools, b, c, {"demo_rate"})
    inline = universe.check_companion_tests(
        real_engine.root, b, c, json.loads(json.dumps(report)), composer=tools.composer
    )
    pooled = universe.check_companion_tests(
        real_engine.root,
        b,
        c,
        json.loads(json.dumps(report)),
        composer=tools.composer,
        workers=2,
    )
    assert pooled == inline
    assert not pooled["passed"]


# Finding 4: an interface declaration never cancels a behaviour date.


def test_r2_4_an_interface_declaration_keeps_the_behaviour_date(tools, tmp_path):
    later = "      - effective_from: '2026-01-01'\n        formula: '2'\n"
    files = {
        PRIMARY: BENEFIT.format(extra=""),
        "programs/us/benefit/fy-2026.yaml": BENEFIT_PROGRAM,
    }
    labelled = BENEFIT.format(extra=later).replace(
        "    kind: derived\n", "    kind: derived\n    label: Reviewed benefit\n"
    )
    b, c = _trees(tmp_path, files, {PRIMARY: labelled})
    report = {
        "behavior_changes": [
            {
                "name": "benefit",
                "first_difference": "2026-01-01",
                "declared_effective_from": "2026-01-01",
            }
        ],
        "exports": {
            "added": [],
            "removed": [],
            "type_changed": [{"name": "benefit", "fields": ["label"], "readers": []}],
        },
    }
    declared = universe.declared_changes(report)
    assert declared == {
        "benefit": universe.Permission(
            fields=frozenset({"label"}), definitions_from="2026-01-01"
        )
    }
    units = universe.enumerate_units(b)
    outcome = universe.compare_trees(
        universe.run_tree(tools, b, units),
        universe.run_tree(tools, c, units),
        units,
        primary=PRIMARY,
        declared=declared,
    )
    assert any(
        r.startswith("programs/us/benefit/fy-2026.yaml:")
        and "before its declared effective date 2026-01-01" in r
        for r in outcome["refusals"]
    ), outcome["refusals"]


def _oracle(before, after, declarations) -> bool:
    """Accepted iff each changed aspect is covered, restrictions intersected."""
    kinds = [kind for kind, _ in declarations]
    if before is None:
        return "added" in kinds
    if after is None:
        return "removed" in kinds
    changed = {
        key
        for key in set(before) | set(after)
        if key not in universe.DESCRIPTIVE_ENTRY_FIELDS
        and before.get(key) != after.get(key)
    }
    interface_lists = [
        set(value) for kind, value in declarations if kind == "interface"
    ]
    allowed = set.intersection(*interface_lists) if interface_lists else set()
    if changed - universe.DEFINITION_ENTRY_FIELDS - allowed:
        return False
    if changed & universe.DEFINITION_ENTRY_FIELDS:
        dates = [value for kind, value in declarations if kind == "behaviour" and value]
        if not dates:
            return False
        date = max(dates)
        return universe._before(universe._timeline(before), date) == universe._before(
            universe._timeline(after), date
        )
    return True


def _report_of(name, declarations) -> dict:
    report = {
        "behavior_changes": [],
        "exports": {"added": [], "removed": [], "type_changed": []},
    }
    for kind, value in declarations:
        if kind == "behaviour":
            report["behavior_changes"].append(
                {
                    "name": name,
                    "first_difference": value,
                    "declared_effective_from": value,
                }
            )
        elif kind == "interface":
            report["exports"]["type_changed"].append(
                {"name": name, "fields": sorted(value)}
            )
        else:
            report["exports"][kind].append(name)
    return report


def test_r2_4_permissions_combine_by_intersection_property():
    """Every combination of declarations, in every order, on entry pairs.

    The decision equals the intersection oracle, does not depend on the
    order of the declarations, and adding a declaration never turns a
    refusal of a pre-date change into an acceptance.
    """
    import itertools
    import random

    def entry(versions, label="L", unit="USD"):
        value = {
            "id": "us:statutes/1/rate#r",
            "name": "r",
            "label": label,
            "unit": unit,
        }
        if versions is None:
            value["expr"] = {"v": "1"}
        else:
            value["versions"] = [
                {"effective_from": start, "expr": {"v": v}} for start, v in versions
            ]
        return value

    open_ended = entry(None)
    dated = entry([("2020-01-01", "1")])
    later = entry([("2020-01-01", "1"), ("2026-01-01", "2")])
    entries = [
        None,
        open_ended,
        dated,
        later,
        entry([("2020-01-01", "1")], label="M"),
        entry([("2020-01-01", "1"), ("2026-01-01", "2")], label="M"),
        entry([("2020-01-01", "1")], unit="EUR"),
        entry([("2018-01-01", "0"), ("2020-01-01", "1")]),
    ]
    pool = [
        ("behaviour", "2026-01-01"),
        ("behaviour", "2018-01-01"),
        ("interface", frozenset({"label"})),
        ("interface", frozenset({"label", "unit"})),
        ("added", None),
        ("removed", None),
    ]
    rng = random.Random(7)
    checked = 0
    for before, after in itertools.product(entries, repeat=2):
        if before is None and after is None or before == after:
            continue
        for size in range(0, 4):
            for declarations in itertools.combinations(pool, size):
                decisions = set()
                for order in {
                    tuple(declarations),
                    tuple(rng.sample(declarations, len(declarations))),
                }:
                    declared = universe.declared_changes(_report_of("r", order))
                    permission = declared.get("r", universe.Permission())
                    refusals = universe.permission_refusals(
                        "u", "r", before, after, permission
                    )
                    decisions.add(not refusals)
                assert len(decisions) == 1, (before, after, declarations)
                accepted = decisions.pop()
                assert accepted == _oracle(before, after, declarations), (
                    before,
                    after,
                    declarations,
                )
                checked += 1
                # Monotone in restrictions: an extra interface or behaviour
                # declaration cannot accept a definition change before the
                # earliest date that every behaviour declaration allows.
                behaviour = [v for k, v in declarations if k == "behaviour"]
                if (
                    before is not None
                    and after is not None
                    and behaviour
                    and universe._before(universe._timeline(before), max(behaviour))
                    != universe._before(universe._timeline(after), max(behaviour))
                ):
                    for extra in pool:
                        if extra[0] == "behaviour" and extra[1] < max(behaviour):
                            continue
                        widened = universe.declared_changes(
                            _report_of("r", (*declarations, extra))
                        )["r"]
                        assert universe.permission_refusals(
                            "u", "r", before, after, widened
                        ), (declarations, extra)
    assert checked > 1000


def test_r2_4_combine_is_an_intersection():
    dated = universe.Permission(definitions_from="2026-01-01")
    earlier = universe.Permission(definitions_from="2020-01-01")
    label = universe.Permission(fields=frozenset({"label"}))
    both = universe.Permission(fields=frozenset({"label", "unit"}))
    assert (
        dated.combine(label)
        == label.combine(dated)
        == universe.Permission(
            fields=frozenset({"label"}), definitions_from="2026-01-01"
        )
    )
    assert dated.combine(earlier).definitions_from == "2026-01-01"
    assert label.combine(both).fields == frozenset({"label"})
    with pytest.raises(universe.UniverseError, match="Permission records"):
        universe.compare_unit(
            "u",
            "module",
            _result(error="x"),
            _result(error="x"),
            primary_target="us:p",
            declared={"r"},
        )


@pytest.mark.parametrize(
    "reference",
    [
        "us:statutes/1/../1/rate",
        "us:statutes/./1/rate",
        "us:statutes//1/rate",
        "us:statutes/1/rate.yaml",
        "us:statutes/1/rate.yml",
        "us:statutes/1/rate.test",
        "us:statutes/1/rate.json",
        "us:~/rate",
        "us:statutes/$HOME/rate",
        "us:statutes/1/rate#a#b",
        "us:statutes/1/rate#in put",
        " us:statutes/1/rate",
        "'us:statutes/1/rate'",
        "us:rate",
        "https://example.org/x",
        "US:statutes/1/rate",
        "/abs/us/statutes/1/rate",
        "statutes/1/rate",
        7,
    ],
)
def test_only_exact_canonical_references_name_a_module(reference):
    assert universe._reference_module(reference) is None


def test_exact_references_name_their_module():
    assert universe._reference_module("us:statutes/1/rate") == PRIMARY
    assert universe._reference_module("us-la:statutes/47:32#x.y") == (
        "us-la/statutes/47:32.yaml"
    )


@pytest.mark.parametrize(
    "path,text,expected",
    [
        ("bulk/x.yaml", "a: [unclosed\n", "bulk/x.yaml: not YAML"),
        ("bulk/x.yaml", "imports: us:statutes/1/rate\n", "imports is not a list"),
        (
            "programs/us/q/fy-2026.yaml",
            "program: us/q\nperiod: '2026'\noutputs: [x]\nscope:\n"
            "  jurisdictions: [../x]\n  federal: [statutes/1/rate]\n",
            "scope jurisdiction '../x' is not one",
        ),
        (
            "programs/us/q/fy-2026.yaml",
            "program: us/q\nperiod: '2026'\noutputs: [x]\nscope:\n"
            "  federal: [statutes/1/missing]\n",
            "scope anchor 'us:statutes/1/missing' names no module",
        ),
    ],
)
def test_the_scan_refuses_malformed_reference_carriers(tmp_path, path, text, expected):
    b, _c = _trees(tmp_path, _base_files(**{path: text}), {})
    problems = universe.reference_issues(b, universe.enumerate_units(b))
    assert any(expected in p for p in problems), problems


def test_the_test_executor_must_resolve_only_in_the_tree(
    tools, real_engine, tmp_path, monkeypatch
):
    from axiom_encode.harness import validator_pipeline

    files = _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST})
    b, _c = _trees(tmp_path, files, {})
    other = (tmp_path / "rulespec-ca").resolve()
    real = validator_pipeline.ValidatorPipeline._rulespec_compile_roots
    monkeypatch.setattr(
        validator_pipeline.ValidatorPipeline,
        "_rulespec_compile_roots",
        lambda self: (*real(self), other),
    )
    with pytest.raises(universe.UniverseError, match="not exactly the tree"):
        universe.run_companion_tests(real_engine.root, b, "us/statutes/1/amount.yaml")


def test_a_behaviour_record_keeps_the_later_of_its_two_dates():
    report = {
        "behavior_changes": [
            {
                "name": "r",
                "declared_effective_from": "2026-01-01",
                "first_difference": "2025-01-01",
            },
            {"name": "s"},
        ]
    }
    declared = universe.declared_changes(report)
    assert declared["r"].definitions_from == "2026-01-01"
    # A record with no date permits no change of the definitions.
    assert declared["s"] == universe.Permission()


def test_trees_at_paths_of_unequal_length_refuse(tmp_path, monkeypatch):
    b = tmp_path / "base" / "rulespec-us"
    c = tmp_path / "candidate" / "rulespec-us"
    for tree in (b, c):
        _write(tree, _base_files())
    monkeypatch.setattr(
        universe, "run_tree", lambda *a, **k: pytest.fail("compiled before refusing")
    )
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), validation_engine_checkout=Path("/e")
    )
    with pytest.raises(universe.UniverseError, match="unequal length"):
        universe.validate_replacement(
            tools, b, c, primary=PRIMARY, declared={}, workers=1
        )


def test_labels_cover_the_path_mangled_into_file_names():
    tree, work = Path("/x/b/rulespec-us"), Path("/w/unit-1")
    text = "failed to write `/w/unit-1/_x_b_rulespec-us_us_a.yaml.json` in /x/b/rulespec-us"
    other = text.replace("/x/b/", "/x/c/").replace("_x_b_", "_x_c_")
    assert universe._labelled(text, tree, work) == universe._labelled(
        other, Path("/x/c/rulespec-us"), work
    )


def test_the_line_for_people_is_the_error_and_not_an_engine_warning():
    tree, work = Path("/x/b/rulespec-us"), Path("/w/unit-1")
    error = "failed to load `/x/b/rulespec-us/us/a.yaml`"
    text = f"warning[unknown_key]: `/x/b/rulespec-us/us/a.yaml`\n{error}\nmore"
    failure = universe._failure("compile: ", text, tree, work)
    assert failure.error == "compile: failed to load `<tree>/us/a.yaml`"
    # The comparison still covers the whole diagnostic.
    without = universe._failure("compile: ", f"{error}\nmore", tree, work)
    assert without.error == failure.error
    assert without.error_sha256 != failure.error_sha256


# --- Review round 3 of #2424 ------------------------------------------------------
#
# General lesson: decide on the decoded structure, never on raw text; a setup
# error on both trees is not evidence that the trees agree.


def test_r3_1_an_escaped_extends_key_is_decoded_and_refused(tools, tmp_path):
    targets = _place_decoys(tmp_path)
    reference = f'"\\u0065xtends": {targets["cache"]}\n'
    b, _c = _trees(tmp_path, _reader_files(reference), {})
    units = universe.enumerate_units(b)
    # The program engine decodes the key and reads the outside file; the
    # engine-closure cross-check catches its entries.
    with pytest.raises(universe.UniverseError, match="outside the import closure"):
        universe.run_tree(tools, b, units)
    assert "us/statutes/1/reader.yaml: declares an extends key" in (
        universe.reference_issues(b, units)
    )


def test_r3_1_escaped_import_prefixes_are_decoded_for_isolation(tmp_path):
    files = _base_files(
        **{
            "us/statutes/1/reader.yaml": 'format: rulespec/v1\nimports:\n  - "\\u0075s-zz:statutes/1/x"\nrules: []\n'
        }
    )
    b, _c = _trees(tmp_path, files, {})
    assert "us-zz" in universe.import_prefixes(b, universe.enumerate_units(b))


X_COMPOSITION = """\
format: rulespec/v1
module:
  kind: composition
  summary: X as a composition module.
imports:
  - us:statutes/9/xp
rules: []
"""
X_PARAMETER = X_MODULE.replace("Independent of everything.", "X's parameter.")
X_COMPOSITION_TEST = X_TEST.replace("us:statutes/9/x#p", "us:statutes/9/xp#p")
X_PROGRAM = """\
program: us/x
period: '2026'
outputs:
  - p
scope:
  federal:
    - statutes/9/x
"""


def test_r3_2_a_composition_companion_runs_with_the_composer_and_refuses(
    tools, real_engine, tmp_path
):
    files = _base_files(
        **{
            "us/statutes/1/q.yaml": Q_INPUT,
            "us/statutes/1/bridge.yaml": BRIDGE_PQ,
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/x.yaml": X_COMPOSITION,
            "us/statutes/9/x.test.yaml": X_COMPOSITION_TEST,
            "programs/us/x/fy-2026.yaml": X_PROGRAM,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: P_WITH_INPUT})
    before = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/9/x.yaml", tools.composer
    )
    assert before["cases"] == {"0:x_case": "pass"}, before
    validated = _validate(tools, b, c, {"demo_rate"})
    report = universe.check_companion_tests(
        real_engine.root,
        b,
        c,
        json.loads(json.dumps(validated)),
        composer=tools.composer,
    )
    assert any(
        r.startswith("us/statutes/9/x.yaml under ") and "companion" in r
        for r in report["refusals"]
    ), report["refusals"]
    # Worker processes receive the composer too and give the same outcome.
    pooled = universe.check_companion_tests(
        real_engine.root,
        b,
        c,
        json.loads(json.dumps(validated)),
        composer=tools.composer,
        workers=2,
    )
    assert pooled == report


def test_r3_2_without_the_composer_the_stage_refuses(tmp_path):
    report = {"refusals": [], "passed": True, "units": []}
    with pytest.raises(universe.UniverseError, match="bound composer"):
        universe.check_companion_tests(
            Path("/engine"), tmp_path, tmp_path, report, composer=None
        )


def test_r3_2_a_composer_that_is_not_executable_refuses(real_engine, tmp_path):
    b, _c = _trees(
        tmp_path, _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST}), {}
    )
    with pytest.raises(universe.UniverseError, match="not an executable file"):
        universe.run_companion_tests(
            real_engine.root, b, "us/statutes/1/amount.yaml", tmp_path / "missing"
        )


@pytest.mark.parametrize(
    "status,kind,refused",
    [
        ("pre-existing-failure", "atomic-compile", False),
        ("pre-existing-failure", "composed-compile", False),
        ("pre-existing-failure", "owner-resolution", True),
        ("pre-existing-failure", "composer", True),
        ("identical", "composed-compile", True),
        ("pre-existing-failure", "setup", True),
        ("pre-existing-failure", "run", True),
        ("identical", "atomic-compile", True),
        ("identical", "setup", True),
    ],
)
def test_r3_2_identical_errors_count_only_as_the_modules_own_compile_failure(
    monkeypatch, companion_trees, status, kind, refused
):
    b, c = companion_trees
    same = {
        "file_error": "e",
        "file_error_sha256": "a" * 64,
        "file_error_stage": kind,
        "cases": {},
    }
    _fake_tests(monkeypatch, {"base": same, "candidate": same})
    report = universe.check_companion_tests(
        Path("/engine"), b, c, _report(status), composer=Path("/c")
    )
    assert bool(report["refusals"]) is refused


RELATION_P = """\
format: rulespec/v1
module:
  summary: The primary, a judgment.
inputs:
  - name: income
    entity: Person
    dtype: Money
    period: Year
    unit: USD
rules:
  - name: p
    kind: derived
    entity: {entity}
    dtype: Judgment
    period: Year
    versions:
      - effective_from: '2020-01-01'
        formula: income > 100
"""
RELATION_Q = """\
format: rulespec/v1
module:
  summary: Reads p only through a derived relation's predicate.
imports:
  - us:statutes/1/rate
rules:
  - name: member_of_household
    kind: data_relation
    data_relation:
      arity: 2
      arguments: [Person, Household]
  - name: eligible
    kind: derived_relation
    derived_relation:
      arity: 2
      source_relation: member_of_household
      entity: EligibleUnit
      member_relation: eligible_members
      slot_entities: [Person, Household]
    versions:
      - effective_from: '2020-01-01'
        formula: member_of_household and p
  - name: q
    kind: derived
    entity: EligibleUnit
    dtype: Integer
    period: Year
    versions:
      - effective_from: '2020-01-01'
        formula: len(eligible_members)
"""


def test_r3_3_a_relation_predicate_reads_the_primary_interface(tools, tmp_path):
    files = {
        PRIMARY: RELATION_P.format(entity="Person"),
        "us/statutes/1/q.yaml": RELATION_Q,
    }
    b, c = _trees(tmp_path, files, {PRIMARY: RELATION_P.format(entity="Household")})
    units = universe.enumerate_units(b)
    base = universe.run_tree(tools, b, units)
    candidate = universe.run_tree(tools, c, units)
    q_base = base["us/statutes/1/q.yaml"]
    assert q_base.ok, q_base.error
    # The only reference to p outside the primary is inside a relation.
    q_entries = [
        entry
        for kind in ("derived", "parameters")
        for entry in q_base.artifact["program"].get(kind) or []
        if not str(entry.get("id", "")).startswith("us:statutes/1/rate#")
    ]
    assert "p" not in {
        s for e in q_entries for s in universe._all_strings(e.get("expr"))
    }
    report = universe.compare_trees(
        base,
        candidate,
        units,
        primary=PRIMARY,
        declared={"p": universe.Permission(fields=frozenset({"entity"}))},
    )
    assert any(
        r.startswith("us/statutes/1/q.yaml: the interface of")
        for r in report["refusals"]
    ), report["refusals"]


def test_a_tree_path_too_long_for_the_executor_refuses(tmp_path, monkeypatch):
    long_module = "us/statutes/" + "a" * 200 + ".yaml"
    b, c = _trees(tmp_path, _base_files(**{long_module: SHARED}), {})
    monkeypatch.setattr(
        universe, "run_tree", lambda *a, **k: pytest.fail("compiled before refusing")
    )
    tools = universe.Tools(
        Path("/v"), Path("/p"), Path("/c"), validation_engine_checkout=Path("/e")
    )
    with pytest.raises(universe.UniverseError, match="too long for the test executor"):
        universe.validate_replacement(
            tools, b, c, primary=PRIMARY, declared={}, workers=1
        )


@pytest.mark.parametrize(
    "before_kind,after_kind",
    [
        ("setup", "atomic-compile"),
        ("atomic-compile", "setup"),
        ("run", "atomic-compile"),
        ("composed-compile", "atomic-compile"),
        ("composer", "composed-compile"),
        ("owner-resolution", "composed-compile"),
    ],
)
def test_r3_2_both_errors_must_be_compile_failures(
    monkeypatch, companion_trees, before_kind, after_kind
):
    b, c = companion_trees

    def error(kind):
        return {
            "file_error": "e",
            "file_error_sha256": "a" * 64,
            "file_error_stage": kind,
            "cases": {},
        }

    _fake_tests(
        monkeypatch, {"base": error(before_kind), "candidate": error(after_kind)}
    )
    report = universe.check_companion_tests(
        Path("/engine"), b, c, _report("pre-existing-failure"), composer=Path("/c")
    )
    assert report["refusals"]


@pytest.mark.parametrize(
    "outcome",
    [
        # The shape the executor returns for a compile failure: after the
        # lane's own successful compile it is still a run-stage failure.
        {"cases": 0, "compiled": 0, "failures": [{"case": None, "message": "x"}]},
        {"cases": 1, "compiled": 1, "failures": [{"case": None, "message": "x"}]},
        {"cases": 1, "compiled": 1, "failures": [{"case": "other", "message": "x"}]},
    ],
)
def test_r4_2_counters_never_decide_the_stage(
    real_engine, tmp_path, monkeypatch, outcome
):
    from axiom_encode import cli

    b, _c = _trees(
        tmp_path, _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST}), {}
    )
    monkeypatch.setattr(
        cli, "_execute_rulespec_test_file", hides_environment(lambda *a, **k: outcome)
    )
    result = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/1/amount.yaml"
    )
    assert result["file_error_stage"] == "run"


# --- Review round 4 of #2424 ------------------------------------------------------

UNIT_P = """\
format: rulespec/v1
module:
  summary: A rounded amount in a currency the module defines.
units:
  - name: USD
    kind: currency
    minor_units: {minor}
rules:
  - name: p
    kind: derived
    entity: Person
    dtype: Money
    period: Year
    unit: USD
    rounding: floor
    versions:
      - effective_from: '2020-01-01'
        formula: '1.99'
"""
UNIT_Q = """\
format: rulespec/v1
module:
  summary: Reads p; names no unit.
imports:
  - us:statutes/1/rate
rules:
  - name: q
    kind: derived
    entity: Person
    dtype: Decimal
    period: Year
    versions:
      - effective_from: '2020-01-01'
        formula: p
"""


def test_r4_1_a_unit_definition_change_is_a_behaviour_change_of_its_users(
    tools, tmp_path
):
    # The reviewer's input: USD minor_units 2 -> 0 changes p and q from 1.99
    # to 1; replacement_check sees only a module change of `units`.
    files = {PRIMARY: UNIT_P.format(minor=2), "us/statutes/1/q.yaml": UNIT_Q}
    b, c = _trees(tmp_path, files, {PRIMARY: UNIT_P.format(minor=0)})
    units = universe.enumerate_units(b)
    base = universe.run_tree(tools, b, units)
    candidate = universe.run_tree(tools, c, units)
    q_base = base["us/statutes/1/q.yaml"].artifact
    q_entry = next(e for e in q_base["program"]["derived"] if e["name"] == "q")
    assert q_entry.get("unit") is None  # q names no unit: only p's resolution changes
    # No per-output declaration (a bare module change of `units`): refused.
    report = universe.compare_trees(
        base, candidate, units, primary=PRIMARY, declared={}
    )
    assert any(
        r
        == "us/statutes/1/q.yaml: primary entry us:statutes/1/rate#p changed undeclared"
        for r in report["refusals"]
    ), report["refusals"]
    # An interface declaration naming the unit does not cover it either.
    report = universe.compare_trees(
        base,
        candidate,
        units,
        primary=PRIMARY,
        declared={"p": universe.Permission(fields=frozenset({"unit", "rounding"}))},
    )
    assert any("no behaviour change is declared" in r for r in report["refusals"])
    # A behaviour declaration must cover every date the unit applies at: the
    # program engine applies p's lone version at every date, so any declared
    # date leaves a changed definition before it.
    report = universe.compare_trees(
        base,
        candidate,
        units,
        primary=PRIMARY,
        declared={"p": universe.Permission(definitions_from="2026-01-01")},
    )
    assert any(
        "behaves differently before its declared effective date" in r
        for r in report["refusals"]
    ), report["refusals"]


def test_r4_1_the_unit_definition_is_part_of_each_entry():
    usd2 = {"name": "USD", "kind": "currency", "minor_units": 2}
    usd0 = {"name": "USD", "kind": "currency", "minor_units": 0}
    entry = {"id": "us:statutes/1/rate#p", "name": "p", "unit": "USD", "expr": {"v": 1}}
    before, _o, _r = universe.split_entries(
        _artifact([entry], units=[usd2]), "us:statutes/1/rate"
    )
    after, _o, _r = universe.split_entries(
        _artifact([entry], units=[usd0]), "us:statutes/1/rate"
    )
    key = "derived:us:statutes/1/rate#p"
    assert before[key][universe.EFFECTIVE_UNIT_FIELD] == [usd2]
    assert universe._timeline(before[key]) != universe._timeline(after[key])


X_IMPLICIT = """\
format: rulespec/v1
module:
  kind: composition
  summary: X as a composition module with an output.
imports:
  - us:statutes/9/xp
rules:
  - name: x_out
    kind: derived
    entity: Person
    dtype: Decimal
    period: Year
    versions:
      - effective_from: '2020-01-01'
        formula: p
"""
X_IMPLICIT_PROGRAM = """\
program: us/x-implicit
period: '2026'
outputs:
  - x_out
"""


def test_r5_an_owner_only_the_composer_finds_is_tested_under_it(
    tools, real_engine, tmp_path
):
    # The reviewer's input: an implicit-scope program the pinned composer
    # composes with X; the executor's owner resolver finds no owner on either
    # tree. An identical setup failure is not a pre-existing compile failure.
    files = _base_files(
        **{
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/x.yaml": X_IMPLICIT,
            "us/statutes/9/x.test.yaml": X_COMPOSITION_TEST.replace(
                "us:statutes/1/bridge#input.income: 100", "{}"
            ),
            "programs/us/x-implicit/fy-2026.yaml": X_IMPLICIT_PROGRAM,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    units = universe.enumerate_units(b)
    base = universe.run_tree(tools, b, units)
    assert base["programs/us/x-implicit/fy-2026.yaml"].ok  # the composer includes X
    result = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/9/x.yaml", tools.composer
    )
    assert result["file_error_stage"] == "owner-resolution", result
    report = _validate(tools, b, c, set())
    assert _unit(report, "us/statutes/9/x.yaml")["status"] == "pre-existing-failure"
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    # Review round 5: ownership comes from the pinned composer. It composes X
    # into the implicit-scope program, so X is owned by that program and its
    # companion runs under it, although the resolver finds no owner.
    assert report["unowned_composition_modules"] == []
    assert report["composition_owners"] == [
        {
            "path": "us/statutes/9/x.yaml",
            "owners": ["programs/us/x-implicit/fy-2026.yaml"],
        }
    ]
    # It ran: the validation engine refuses the composer's corpus-key import
    # in this composed program on both trees (an identical composed-compile
    # failure, accepted and listed under that owner by option C).
    tests = _unit(report, "us/statutes/9/x.yaml")["tests"]
    run = tests["programs/us/x-implicit/fy-2026.yaml"]["candidate"]
    assert run["file_error_stage"] == "composed-compile", run
    assert [item["owner"] for item in report["accepted_composed_compile_failures"]] == [
        "programs/us/x-implicit/fy-2026.yaml"
    ]


def test_r4_2_a_composer_timeout_is_a_composition_stage_refusal(
    tools, real_engine, tmp_path, monkeypatch
):
    import subprocess as real_subprocess

    from axiom_encode.harness import validator_pipeline

    files = _base_files(
        **{
            "us/statutes/1/q.yaml": Q_INPUT,
            "us/statutes/1/bridge.yaml": BRIDGE_PQ,
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/x.yaml": X_COMPOSITION,
            "us/statutes/9/x.test.yaml": X_COMPOSITION_TEST,
            "programs/us/x/fy-2026.yaml": X_PROGRAM,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    report = _validate(tools, b, c, set())
    composer = str(Path(tools.composer).resolve())
    real_run = validator_pipeline.subprocess.run

    @hides_environment
    def timing_out(command, *args, **kwargs):
        if command and str(command[0]) == composer:
            raise real_subprocess.TimeoutExpired(command, kwargs.get("timeout", 300))
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(validator_pipeline.subprocess, "run", timing_out)
    result = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/9/x.yaml", tools.composer
    )
    assert result["file_error_stage"] == "composer", result
    assert "timed out" in result["file_error"]
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any(
        r.startswith(
            "us/statutes/9/x.yaml under programs/us/x/fy-2026.yaml: companion test errors"
        )
        for r in report["refusals"]
    ), report["refusals"]


def test_r4_2_a_module_that_fails_to_compile_is_an_atomic_compile_stage(
    tools, real_engine, tmp_path
):
    broken = AMOUNT.replace("us:statutes/1/rate", "us:statutes/1/missing")
    files = _base_files(
        **{
            "us/statutes/1/amount.yaml": broken,
            "us/statutes/1/amount.test.yaml": AMOUNT_TEST,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    result = universe.run_companion_tests(
        real_engine.root, b, "us/statutes/1/amount.yaml", tools.composer
    )
    assert result["file_error_stage"] == "atomic-compile", result
    report = _validate(tools, b, c, set())
    assert (
        _unit(report, "us/statutes/1/amount.yaml")["status"] == "pre-existing-failure"
    )
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert not any(
        r.startswith("us/statutes/1/amount.yaml") for r in report["refusals"]
    )


# --- Owner decision 2026-12-03, option C: composed-compile failures ----------------

X_C = """\
format: rulespec/v1
module:
  kind: composition
  summary: X composes the primary, xp and {extra}.
imports:
  - us:statutes/1/rate
  - us:statutes/9/xp
{more}rules: []
"""
X_C_TEST = """\
- name: x_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input: {{}}
  output:
    us:statutes/9/xp#p: {value}
"""
BROKEN_IMPORT = """\
format: rulespec/v1
module:
  summary: Retired metadata the validation engine refuses ({missing}).
  source_verification:
    values: {{}}
rules: []
"""


PLURAL_CITATIONS = """\
format: rulespec/v1
module:
  summary: Retired plural citations the validation engine refuses.
  source_verification:
    corpus_citation_paths:
      - us/statute/1/a
      - us/statute/1/b
rules: []
"""


def _option_c_files(*, broken_dependency: bool, test_value: str = "1") -> dict:
    more = "  - us:statutes/9/xbroken\n" if broken_dependency else ""
    files = _base_files(
        **{
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/x.yaml": X_C.format(extra="more", more=more),
            "us/statutes/9/x.test.yaml": X_C_TEST.format(value=test_value),
            "programs/us/x/fy-2026.yaml": X_PROGRAM,
        }
    )
    if broken_dependency:
        files["us/statutes/9/xbroken.yaml"] = BROKEN_IMPORT.format(missing="nowhere")
    # Modules that exist (so every import resolves) but that the validation
    # engine refuses: the composed compile fails with their names.
    files["us/statutes/9/bad_b.yaml"] = BROKEN_IMPORT.format(missing="bad_b")
    files["us/statutes/9/bad_c.yaml"] = PLURAL_CITATIONS
    return files


def _stage(real_engine, tools, tree, module="us/statutes/9/x.yaml"):
    return universe.run_companion_tests(real_engine.root, tree, module, tools.composer)


def _x_refusals(report):
    return [r for r in report["refusals"] if r.startswith("us/statutes/9/x.yaml")]


def test_option_c_identical_composed_compile_failure_is_accepted_and_listed(
    tools, real_engine, tmp_path
):
    files = _option_c_files(broken_dependency=True)
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    before, after = _stage(real_engine, tools, b), _stage(real_engine, tools, c)
    assert before["file_error_stage"] == "composed-compile", before
    assert before["file_error_sha256"] == after["file_error_sha256"]
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert _x_refusals(report) == []
    assert report["accepted_composed_compile_failures"] == [
        {
            "path": "us/statutes/9/x.yaml",
            "owner": "programs/us/x/fy-2026.yaml",
            "diagnostic_sha256": after["file_error_sha256"],
        }
    ]
    assert report["composition_owners"] == [
        {"path": "us/statutes/9/x.yaml", "owners": ["programs/us/x/fy-2026.yaml"]}
    ]


def test_option_c_different_composed_compile_diagnostics_refuse(
    tools, real_engine, tmp_path
):
    # The primary's own broken import names another missing module on C.
    broken_b = RATE.format(value="0.25").replace(
        "rules:", "imports:\n  - us:statutes/9/bad_b\nrules:"
    )
    broken_c = broken_b.replace("bad_b", "bad_c")
    files = _option_c_files(broken_dependency=False)
    files[PRIMARY] = broken_b
    b, c = _trees(tmp_path, files, {PRIMARY: broken_c})
    before, after = _stage(real_engine, tools, b), _stage(real_engine, tools, c)
    assert before["file_error_stage"] == after["file_error_stage"] == "composed-compile"
    assert before["file_error_sha256"] != after["file_error_sha256"]
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any("companion test errors" in r for r in _x_refusals(report)), report[
        "refusals"
    ]
    assert report["accepted_composed_compile_failures"] == []


@pytest.mark.parametrize("value,refused", [("1", False), ("2", True)])
def test_option_c_first_compile_on_c_needs_every_case_to_pass(
    tools, real_engine, tmp_path, value, refused
):
    broken = RATE.format(value="0.25").replace(
        "rules:", "imports:\n  - us:statutes/9/bad_b\nrules:"
    )
    files = _option_c_files(broken_dependency=False, test_value=value)
    files[PRIMARY] = broken
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25")})
    assert _stage(real_engine, tools, b)["file_error_stage"] == "composed-compile"
    assert _stage(real_engine, tools, c)["file_error"] is None
    report = _validate(tools, b, c, {"demo_rate"})
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert bool(_x_refusals(report)) is refused, report["refusals"]
    if refused:
        assert _x_refusals(report) == [
            "us/statutes/9/x.yaml under programs/us/x/fy-2026.yaml: companion case "
            "x_case fails on C, where the "
            "composed program first compiles"
        ]


def test_option_c_compiles_on_b_and_fails_on_c_refuses(tools, real_engine, tmp_path):
    broken = RATE.format(value="0.25").replace(
        "rules:", "imports:\n  - us:statutes/9/bad_c\nrules:"
    )
    files = _option_c_files(broken_dependency=False)
    b, c = _trees(tmp_path, files, {PRIMARY: broken})
    assert _stage(real_engine, tools, c)["file_error_stage"] == "composed-compile"
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any("companion test errors" in r for r in _x_refusals(report))


def test_option_c_the_binding_lists_the_accepted_failures():
    report = {
        "schema": universe.REPORT_SCHEMA,
        "primary": PRIMARY,
        "passed": True,
        "refusals": [],
        "units": [],
        "companion_test_selection": {
            "mode": "affected",
            "test_files": 4,
            "runs": 3,
            "skipped": 1,
            "skipped_sha256": "c" * 64,
        },
        "accepted_composed_compile_failures": [
            {
                "path": "us/b.yaml",
                "owner": "programs/p.yaml",
                "diagnostic_sha256": "b" * 64,
            },
            {
                "path": "us/a.yaml",
                "owner": "programs/p.yaml",
                "diagnostic_sha256": "a" * 64,
            },
        ],
    }
    field = universe.binding_field(
        report,
        base_read_set={"sha256": "0" * 64, "count": 1},
        candidate_read_set={"sha256": "0" * 64, "count": 1},
        tools=universe.Tools(Path("/v"), Path("/p"), Path("/c")),
        declared={},
    )
    assert field["accepted_composed_compile_failures"] == [
        {
            "path": "us/a.yaml",
            "owner": "programs/p.yaml",
            "diagnostic_sha256": "a" * 64,
        },
        {
            "path": "us/b.yaml",
            "owner": "programs/p.yaml",
            "diagnostic_sha256": "b" * 64,
        },
    ]


# --- Owner decision 2026-12-05 (D1): several owners, no owner ----------------------

S_COMPOSITION = """\
format: rulespec/v1
module:
  kind: composition
  summary: A shared composition module.
imports:
  - us:statutes/9/xp
rules: []
"""
S_TEST = """\
- name: s_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input: {{}}
  output:
    {reference}: {value}
"""
OWNER_PROGRAM = """\
program: us/{name}
period: '2026'
outputs:
  - p
scope:
  federal:
    - statutes/9/s
{extra}"""


def _d1_files(test_reference: str, test_value: str, *, owners=("one", "two")):
    files = _base_files(
        **{
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/s.yaml": S_COMPOSITION,
            "us/statutes/9/s.test.yaml": S_TEST.format(
                reference=test_reference, value=test_value
            ),
        }
    )
    for name in owners:
        extra = "    - statutes/1/rate\n" if name == "one" else ""
        files[f"programs/us/{name}/fy-2026.yaml"] = OWNER_PROGRAM.format(
            name=name, extra=extra
        )
    return files


def _s_refusals(report):
    return [r for r in report["refusals"] if r.startswith("us/statutes/9/s.yaml")]


def test_d1_several_owners_all_pass(tools, real_engine, tmp_path):
    files = _d1_files("us:statutes/9/xp#p", "1")
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    assert universe.composition_owners(
        real_engine.root, b, "us/statutes/9/s.yaml", tools.composer
    ) == ["programs/us/one/fy-2026.yaml", "programs/us/two/fy-2026.yaml"]
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert _s_refusals(report) == [], report["refusals"]
    assert report["composition_owners"] == [
        {
            "path": "us/statutes/9/s.yaml",
            "owners": ["programs/us/one/fy-2026.yaml", "programs/us/two/fy-2026.yaml"],
        }
    ]
    tests = _unit(report, "us/statutes/9/s.yaml")["tests"]
    assert set(tests) == {
        "programs/us/one/fy-2026.yaml",
        "programs/us/two/fy-2026.yaml",
    }
    assert all(t["candidate"]["cases"] == {"0:s_case": "pass"} for t in tests.values())


def test_d1_several_owners_one_owner_fails_on_c(tools, real_engine, tmp_path):
    # Only owner "one" scopes the primary, so only its composed program
    # computes demo_rate; the change 0.25 -> 0.3 fails the case under it.
    files = _d1_files("us:statutes/1/rate#demo_rate", "0.25")
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    one = universe.run_companion_tests(
        real_engine.root,
        b,
        "us/statutes/9/s.yaml",
        tools.composer,
        "programs/us/one/fy-2026.yaml",
    )
    assert one["cases"] == {"0:s_case": "pass"}, one
    report = _validate(tools, b, c, {"demo_rate"})
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    refusals = _s_refusals(report)
    assert any("under programs/us/one/fy-2026.yaml" in r for r in refusals), report[
        "refusals"
    ]
    assert not any("under programs/us/two/fy-2026.yaml" in r for r in refusals)


def test_d1_unowned_on_both_trees_is_listed_not_validated(tools, real_engine, tmp_path):
    files = _d1_files("us:statutes/9/xp#p", "1", owners=())
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert _s_refusals(report) == []
    assert report["unowned_composition_modules"] == ["us/statutes/9/s.yaml"]
    assert "tests" not in _unit(report, "us/statutes/9/s.yaml")


def test_d1_owned_on_one_tree_only_refuses(tools, real_engine, tmp_path):
    # The program scopes the primary; on C the primary imports s, so s enters
    # the program's transitive scope on C only.
    files = _d1_files("us:statutes/9/xp#p", "1", owners=())
    files["programs/us/one/fy-2026.yaml"] = BENEFIT_PROGRAM
    importing = RATE.format(value="0.25").replace(
        "rules:", "imports:\n  - us:statutes/9/s\nrules:"
    )
    b, c = _trees(tmp_path, files, {PRIMARY: importing})
    assert (
        universe.composition_owners(
            real_engine.root, b, "us/statutes/9/s.yaml", tools.composer
        )
        == []
    )
    assert "programs/us/one/fy-2026.yaml" in universe.composition_owners(
        real_engine.root, c, "us/statutes/9/s.yaml", tools.composer
    )
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert (
        "us/statutes/9/s.yaml: has an owning ProgramSpec on one tree only"
        in (report["refusals"])
    )


def test_d1_different_owners_on_the_two_trees_refuse(tools, real_engine, tmp_path):
    # Program "two" owns s on both trees; on C the primary imports s, so the
    # program that scopes the primary owns it too.
    files = _d1_files("us:statutes/9/xp#p", "1", owners=("two",))
    files["programs/us/one/fy-2026.yaml"] = BENEFIT_PROGRAM
    importing = RATE.format(value="0.25").replace(
        "rules:", "imports:\n  - us:statutes/9/s\nrules:"
    )
    b, c = _trees(tmp_path, files, {PRIMARY: importing})
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any(
        r.startswith("us/statutes/9/s.yaml: its owning ProgramSpecs differ")
        for r in report["refusals"]
    ), report["refusals"]


# --- Review round 5: owners from the composer; unreadable owner inputs ------------

MERGE_KEY_PROGRAM = """\
program: us/x
period: '2026'
outputs:
  - p
scope:
  <<: {federal: []}
  federal:
    - statutes/9/x
"""


def test_r5_a_program_the_resolver_cannot_read_refuses(tools, real_engine, tmp_path):
    # The reviewer's input: a merge key plus an explicit key in the scope.
    # The static scan and the composer accept it; the resolver's loader does
    # not, and must not turn that into "no owner".
    files = _base_files(
        **{
            "us/statutes/1/q.yaml": Q_INPUT,
            "us/statutes/1/bridge.yaml": BRIDGE_PQ,
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/x.yaml": X_COMPOSITION,
            "us/statutes/9/x.test.yaml": X_COMPOSITION_TEST,
            "programs/us/x/fy-2026.yaml": MERGE_KEY_PROGRAM,
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: P_WITH_INPUT})
    units = universe.enumerate_units(b)
    assert universe.reference_issues(b, units) == []
    report = _validate(tools, b, c, {"demo_rate"})
    assert report["served_by"]["base"]["modules"]["us/statutes/9/x.yaml"] == [
        "programs/us/x/fy-2026.yaml"
    ]
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any(
        "programs/us/x/fy-2026.yaml: the owner resolver cannot read it" in r
        for r in report["refusals"]
    ), report["refusals"]
    assert (
        "us/statutes/9/x.yaml: its owners cannot be established" in report["refusals"]
    )
    assert report["unowned_composition_modules"] == []


def test_r5_a_partial_resolver_owner_set_is_completed_by_the_composer(
    tools, real_engine, tmp_path
):
    # Program "two" scopes X explicitly (the resolver finds it); the
    # implicit-scope program reaches X only through the composer.
    files = _base_files(
        **{
            "us/statutes/9/xp.yaml": X_PARAMETER,
            "us/statutes/9/x.yaml": X_IMPLICIT,
            "us/statutes/9/x.test.yaml": X_COMPOSITION_TEST.replace(
                "us:statutes/1/bridge#input.income: 100", "{}"
            ),
            "programs/us/x-implicit/fy-2026.yaml": X_IMPLICIT_PROGRAM,
            "programs/us/two/fy-2026.yaml": X_PROGRAM.replace("us/x", "us/two"),
        }
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    assert universe.composition_owners(
        real_engine.root, b, "us/statutes/9/x.yaml", tools.composer
    ) == ["programs/us/two/fy-2026.yaml"]
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    owners = ["programs/us/two/fy-2026.yaml", "programs/us/x-implicit/fy-2026.yaml"]
    assert report["composition_owners"] == [
        {"path": "us/statutes/9/x.yaml", "owners": owners}
    ]
    assert set(_unit(report, "us/statutes/9/x.yaml")["tests"]) == set(owners)


def test_r5_served_modules_reads_the_engine_closure():
    units = universe.Units(
        modules=("us/statutes/9/x.yaml", "us-tn/statutes/1/tn.yaml"),
        programs=("programs/a.yaml", "programs/b.yaml", "programs/c.yaml"),
    )
    results = {
        "programs/a.yaml": universe.UnitResult(
            True, None, "a" * 64, loaded_modules=frozenset({"us/statutes/9/x.yaml"})
        ),
        "programs/b.yaml": universe.UnitResult(
            False,
            "compile: x",
            None,
            loaded_modules=frozenset(
                {"us-tn/statutes/1/tn.yaml", "us/statutes/9/x.yaml"}
            ),
        ),
        # Composed, but its closure could not be established.
        "programs/c.yaml": universe.UnitResult(
            False, "compile: x", None, composed_imports=frozenset({"us:a/b"})
        ),
    }
    served, unknown = universe.served_modules(results, units, "us")
    assert served == {
        "us-tn/statutes/1/tn.yaml": ["programs/b.yaml"],
        "us/statutes/9/x.yaml": ["programs/a.yaml", "programs/b.yaml"],
    }
    assert unknown == ["programs/c.yaml"]


def test_r5_without_composer_evidence_composition_owners_refuse(
    tools, real_engine, tmp_path
):
    files = _d1_files("us:statutes/9/xp#p", "1")
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    report = _validate(tools, b, c, set())
    report.pop("served_by")
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert (
        "us/statutes/9/s.yaml: its owners cannot be established" in report["refusals"]
    )


def test_r5_a_program_the_composer_cannot_compose_leaves_owners_unknown(
    tools, real_engine, tmp_path
):
    files = _d1_files("us:statutes/9/xp#p", "1", owners=())
    files["programs/us/broken/fy-2026.yaml"] = (
        "program: us/broken\nperiod: '2026'\noutputs:\n  - no_such_output\n"
    )
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    report = _validate(tools, b, c, set())
    assert report["served_by"]["base"]["unknown_programs"] == [
        "programs/us/broken/fy-2026.yaml"
    ]
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any(
        "the composer did not compose programs/us/broken/fy-2026.yaml" in r
        for r in report["refusals"]
    ), report["refusals"]
    assert report["unowned_composition_modules"] == []


# --- Review round 6: owners from the engine's load closure ---------------------------

Y_EMPTY = """\
format: rulespec/v1
module:
  kind: composition
  summary: An empty composition module.
rules: []
"""
XP_IMPORTING_Y = """\
format: rulespec/v1
module:
  summary: XP, importing Y.
imports:
  - us:statutes/9/y
rules:
  - name: p
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2020-01-01'
        formula: '1'
"""
Y_TEST = """\
- name: y_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input: {}
  output: {}
"""


def test_r6_an_owner_only_the_engine_closure_shows_counts(tools, real_engine, tmp_path):
    # The reviewer's input: the implicit-scope program composes X, X imports
    # XP, XP imports Y on B only. The composer's imports stop at XP; the
    # engine loads Y on B. So the program owns Y on B only, which refuses.
    xp = "us/statutes/9/xp.yaml"
    files = _base_files(
        **{
            xp: XP_IMPORTING_Y,
            "us/statutes/9/x.yaml": X_IMPLICIT,
            "us/statutes/9/y.yaml": Y_EMPTY,
            "us/statutes/9/y.test.yaml": Y_TEST,
            "programs/us/x-implicit/fy-2026.yaml": X_IMPLICIT_PROGRAM,
        }
    )
    b, c = _trees(tmp_path, files, {xp: X_PARAMETER})
    units = universe.enumerate_units(b)
    base = universe.run_tree(tools, b, units)
    program = base["programs/us/x-implicit/fy-2026.yaml"]
    assert not any("statutes/9/y" in item for item in program.composed_imports)
    assert "us/statutes/9/y.yaml" in program.loaded_modules
    candidate = universe.run_tree(tools, c, units)
    assert "us/statutes/9/y.yaml" not in (
        candidate["programs/us/x-implicit/fy-2026.yaml"].loaded_modules
    )
    report = universe.compare_trees(
        base, candidate, units, primary=PRIMARY, declared={}
    )
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert (
        "us/statutes/9/y.yaml: has an owning ProgramSpec on one tree only"
        in (report["refusals"])
    ), report["refusals"]
    assert report["unowned_composition_modules"] == []


@pytest.mark.parametrize(
    "target,expected",
    [
        ("us:statutes/1/rate", "us/statutes/1/rate.yaml"),
        ("us:us/statutes/1/rate", "us/statutes/1/rate.yaml"),
        ("us-tn:statutes/1/tn", "us-tn/statutes/1/tn.yaml"),
        ("us:statutes/1/rate#demo_rate", "us/statutes/1/rate.yaml"),
    ],
)
def test_r6_engine_closure_resolves_both_key_forms(tmp_path, target, expected):
    b, _c = _trees(tmp_path, _base_files(), {})
    closure = universe.engine_closure(b, [target])
    assert expected in closure
    if expected == "us-tn/statutes/1/tn.yaml":
        # tn imports amount, amount imports rate: the closure follows them.
        assert {"us/statutes/1/amount.yaml", "us/statutes/1/rate.yaml"} <= closure


@pytest.mark.parametrize(
    "target,message",
    [
        ("us:statutes/9/nowhere", "resolves to no file"),
        ("statutes/1/rate", "not a canonical reference"),
        ("us:programs/us-tn/demo/fy-2026", "not a module"),
    ],
)
def test_r6_an_unresolvable_import_refuses(tmp_path, target, message):
    b, _c = _trees(tmp_path, _base_files(), {})
    with pytest.raises(universe.UniverseError, match=message):
        universe.engine_closure(b, [target])


def test_r6_an_unresolvable_import_in_a_program_leaves_owners_unknown(
    tools, real_engine, tmp_path
):
    files = _d1_files("us:statutes/9/xp#p", "1", owners=("two",))
    files["programs/us/broken/fy-2026.yaml"] = OWNER_PROGRAM.format(
        name="broken", extra=""
    ).replace("statutes/9/s", "statutes/9/nowhere")
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.25") + "# c\n"})
    units = universe.enumerate_units(b)
    base = universe.run_tree(tools, b, units)
    assert base["programs/us/broken/fy-2026.yaml"].loaded_modules is None
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert any(
        "the composer did not compose programs/us/broken/fy-2026.yaml" in r
        for r in report["refusals"]
    ), report["refusals"]


# --- Review round 7: paths and imports the tools would rewrite --------------------

X_QUOTED_PARAMETER = X_PARAMETER.replace("X's parameter.", "A parameter.")
X_EMPTY_COMPOSITION = """\
format: rulespec/v1
module:
  kind: composition
  summary: An empty composition module.
rules: []
"""
DUPLICATE_CASES = """\
- name: duplicate
  input: {}
  output: {}
- name: duplicate
  input: {}
  output: {}
"""
P_PROGRAM_NO_SCOPE = """\
program: us/x
period: '2026'
outputs:
  - p
"""


def _quoted_files():
    return _base_files(
        **{
            "us/statutes/9/x.yaml": X_EMPTY_COMPOSITION,
            "us/statutes/9/x'.yaml": X_QUOTED_PARAMETER,
            "us/statutes/9/x.test.yaml": DUPLICATE_CASES,
            "programs/us/x/fy-2026.yaml": P_PROGRAM_NO_SCOPE,
        }
    )


def test_r7_a_quoted_module_name_refuses_at_enumeration(tmp_path):
    b, _c = _trees(tmp_path, _quoted_files(), {})
    with pytest.raises(universe.UniverseError, match=r"us/statutes/9/x'\.yaml"):
        universe.enumerate_units(b)


def test_r7_the_composer_import_of_a_quoted_name_is_refused_by_the_closure(
    tools, tmp_path, monkeypatch
):
    # The reviewer's reproduction with the enumeration rule off: the real
    # composer generates ``us:us/statutes/9/x'``; the engine would read it
    # as x.yaml, so the lane's closure refuses it and the program's owners
    # are unknown instead of wrong.
    b, _c = _trees(tmp_path, _quoted_files(), {})
    monkeypatch.setattr(universe, "path_issues", lambda tree: [])
    units = universe.enumerate_units(b)
    work = b.parent / universe.WORK_DIRECTORY
    work.mkdir(exist_ok=True)
    result = universe.compile_program(
        tools, b, "programs/us/x/fy-2026.yaml", work.resolve()
    )
    assert "us:us/statutes/9/x'" in result.composed_imports
    assert result.loaded_modules is None
    assert universe.engine_import_target("us:us/statutes/9/x'") == (
        "us",
        "us/statutes/9/x.yaml",
    )
    served, unknown = universe.served_modules(
        {"programs/us/x/fy-2026.yaml": result},
        universe.Units(units.modules, ("programs/us/x/fy-2026.yaml",)),
        "us",
    )
    assert unknown == ["programs/us/x/fy-2026.yaml"]


@pytest.mark.parametrize(
    "name,reason",
    [
        ("us/statutes/9/x'.yaml", "quote"),
        ('us/statutes/9/x".yaml', "quote"),
        ("us/statutes/9/x`.yaml", "quote"),
        ("us/statutes/9/x#y.yaml", "#"),
        ("us/statutes/9/x\x07.yaml", "control character"),
        ("us/statutes/9/x .yaml", "whitespace at a segment end"),
        ("us/statutes/9/ x.yaml", "whitespace at a segment end"),
        ("us/statutes/9 /x.yaml", "whitespace at a segment end"),
        ("us/statutes/9/é.yaml", "Unicode form NFC"),
        ("us/statutes/9/x.yaml.yaml", "YAML suffix"),
        ("programs/us/x y'/fy-2026.yaml", "quote"),
    ],
)
def test_r7_every_rewritable_path_form_refuses(tmp_path, name, reason):
    root = tmp_path / "t" / "rulespec-us"
    root.mkdir(parents=True)
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("rules: []\n")
    problems = universe.path_issues(root)
    assert any(reason in problem for problem in problems), problems


def test_r7_paths_differing_only_in_case_refuse(tmp_path):
    root = tmp_path / "t" / "rulespec-us"
    (root / "us" / "a").mkdir(parents=True)
    (root / "us" / "a" / "x.yaml").write_text("rules: []\n")
    try:
        (root / "us" / "a" / "X.yaml").write_text("rules: []\n")
    except OSError:
        pytest.skip("the file system cannot hold both names")
    if len(list((root / "us" / "a").iterdir())) < 2:
        pytest.skip("case-insensitive file system: one file only")
    assert any("differ only in case" in p for p in universe.path_issues(root))


@pytest.mark.parametrize(
    "name",
    [
        "us-nh/regulations/he-w-700/He-W 704/04.yaml",  # inner space (on main)
        "us-la/statutes/47:32.yaml",  # colon (on main)
        "us/statutes/9/a–b.yaml",  # en dash (on main)
        "us/statutes/9/50%.yaml",
        "us/statutes/9/x..yaml",
    ],
)
def test_r7_forms_no_tool_rewrites_are_allowed(tmp_path, name):
    root = tmp_path / "t" / "rulespec-us"
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("rules: []\n")
    assert universe.path_issues(root) == []


@pytest.mark.parametrize(
    "target",
    [
        "us:us/statutes/1/rate'",
        'us:statutes/1/rate"',
        " us:statutes/1/rate",
        "us:statutes/1/rate ",
        "us:/statutes/1/rate",
        "us:statutes/1/rate/",
        "us: statutes/1/rate",
    ],
)
def test_r7_the_closure_refuses_an_import_the_engine_reads_differently(
    tmp_path, target
):
    b, _c = _trees(tmp_path, _base_files(), {})
    with pytest.raises(universe.UniverseError, match="would read it differently"):
        universe.engine_closure(b, [target])


def test_r7_engine_import_target_matches_the_engine():
    assert universe.engine_import_target(" 'us:statutes/1/rate#x' ") == (
        "us",
        "statutes/1/rate.yaml",
    )
    assert universe.engine_import_target("us:statutes/1/rate.yaml") == (
        "us",
        "statutes/1/rate.yaml",
    )
    assert universe.engine_import_target("us:/a/b/ ") == ("us", "a/b.yaml")


def test_r7_collisions_after_case_and_unicode_folding_refuse(tmp_path, monkeypatch):
    # Independent of the file system under test: a case-insensitive one
    # cannot hold both names, so the walk is given them directly.
    root = tmp_path / "t" / "rulespec-us"
    root.mkdir(parents=True)
    names = ["x.yaml", "X.yaml", "é.yaml", "é.yaml"]
    monkeypatch.setattr(
        universe.os,
        "walk",
        lambda top, followlinks=False: iter([(str(root / "us" / "a"), [], names)]),
    )
    problems = universe.path_issues(root)
    assert sum("differ only in case or Unicode form" in p for p in problems) == 2


def test_r7_a_quote_at_the_start_of_the_path_is_read_as_the_engine_reads_it(
    tmp_path,
):
    assert universe.engine_import_target("us:'statutes/1/rate") == (
        "us",
        "statutes/1/rate.yaml",
    )
    b, _c = _trees(tmp_path, _base_files(), {})
    with pytest.raises(universe.UniverseError, match="would read it differently"):
        universe.engine_closure(b, ["us:'statutes/1/rate"])


# --- Which companion tests run: the input closure (whole-tree run time) -----------

TN_TEST = """\
- name: tn_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input:
    us:statutes/1/amount#input.demo_income: 1000
  output:
    us-tn:statutes/1/tn#tn_amount: 251
"""
X_ALONE_TEST = """\
- name: x_case
  period:
    period_kind: tax_year
    start: '2026-01-01'
    end: '2026-12-31'
  input: {}
  output:
    us:statutes/9/x#p: 1
"""


def _closure_files(**overrides: str) -> dict[str, str]:
    return _base_files(
        **{
            "us-tn/statutes/1/tn.test.yaml": TN_TEST,
            "us/statutes/9/x.yaml": X_MODULE,
            "us/statutes/9/x.test.yaml": X_ALONE_TEST,
        },
        **overrides,
    )


def test_a_test_with_byte_identical_inputs_is_skipped_and_listed(
    tools, real_engine, tmp_path
):
    b, c = _trees(
        tmp_path, _closure_files(), {PRIMARY: RATE.format(value="0.25") + "# c\n"}
    )
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert report["passed"], report["refusals"]
    skipped = _unit(report, "us/statutes/9/x.yaml")["tests"]
    assert skipped["skipped"] == "inputs byte-identical"
    assert skipped["inputs"] == 2
    # The test of a module two imports away from the primary still runs.
    tn = _unit(report, "us-tn/statutes/1/tn.yaml")["tests"]
    assert tn["candidate"]["cases"] == {"0:tn_case": "pass"}
    selection = report["companion_test_selection"]
    assert (selection["mode"], selection["runs"], selection["skipped"]) == (
        "affected",
        1,
        1,
    )


def test_a_change_two_imports_away_still_runs_the_test_and_refuses(
    tools, real_engine, tmp_path
):
    # Known-bad: tn imports amount, which imports the primary. A selection
    # that followed only direct imports would skip tn's test.
    b, c = _trees(tmp_path, _closure_files(), {PRIMARY: RATE.format(value="0.3")})
    report = _validate(tools, b, c, {"demo_rate"})
    report = universe.check_companion_tests(
        real_engine.root, b, c, report, composer=tools.composer
    )
    assert (
        "us-tn/statutes/1/tn.yaml: companion case tn_case fails on C"
        in (report["refusals"])
    )
    assert _unit(report, "us/statutes/9/x.yaml")["tests"]["skipped"]


def test_the_full_mode_runs_every_test(tools, real_engine, tmp_path):
    b, c = _trees(
        tmp_path, _closure_files(), {PRIMARY: RATE.format(value="0.25") + "# c\n"}
    )
    report = _validate(tools, b, c, set())
    report = universe.check_companion_tests(
        real_engine.root,
        b,
        c,
        report,
        composer=tools.composer,
        tests=universe.TESTS_ALL,
    )
    assert report["passed"], report["refusals"]
    x = _unit(report, "us/statutes/9/x.yaml")["tests"]
    assert x["base"]["cases"] == x["candidate"]["cases"] == {"0:x_case": "pass"}
    assert report["companion_test_selection"]["skipped"] == 0


def test_an_unknown_test_mode_refuses(tmp_path):
    with pytest.raises(universe.UniverseError, match="companion-test mode"):
        universe.check_companion_tests(
            Path("/engine"),
            tmp_path,
            tmp_path,
            {"refusals": [], "units": []},
            composer=Path("/c"),
            tests="some",
        )


def _record_tests(monkeypatch) -> list[Path]:
    trees: list[Path] = []

    def fake(checkout, tree, module, composer=None, owner=None):
        trees.append(Path(tree))
        return _PASSING

    monkeypatch.setattr(universe, "run_companion_tests", fake)
    monkeypatch.setattr(universe, "is_composition_module", lambda *a, **k: False)
    return trees


def _selection_trees(tmp_path, test_text: str, candidate_test: str | None = None):
    files = {
        "us/statutes/1/amount.yaml": X_MODULE,
        "us/statutes/1/amount.test.yaml": test_text,
        "us/statutes/1/other.yaml": X_MODULE,
    }
    changes = {}
    if candidate_test is not None:
        changes["us/statutes/1/amount.test.yaml"] = candidate_test
    return _trees(tmp_path, files, changes)


@pytest.mark.parametrize(
    "test_text",
    [
        "- name: 'case #1'\n  output: {}\n",
        "- name: x\n  output: {\n",
        "- name: x\n  name: y\n  output: {}\n",
    ],
    ids=["inexact-reference", "does-not-parse", "duplicate-key"],
)
def test_a_test_whose_closure_cannot_be_computed_still_runs(
    monkeypatch, tmp_path, test_text
):
    # Known-bad: a ``#`` string that is not an exact module reference, a test
    # file that does not parse, or a duplicate key leaves the closure
    # unknown; identical bytes everywhere must not skip it.
    b, c = _selection_trees(tmp_path, test_text)
    calls = _record_tests(monkeypatch)
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("identical")
    )
    assert sorted(calls) == sorted([b, c])
    assert report["refusals"] == []
    assert report["companion_test_selection"]["skipped"] == 0


@pytest.mark.parametrize(
    "test_text",
    [
        "- name: x\n  output: {}\n- name: x\n  output: {}\n",
        "- name: x\n  output: {}\n  expected_refusal: {}\n",
        "cases: 1\n",
        "- 1\n",
    ],
    ids=["duplicate-names", "expected-refusal", "no-case-list", "non-mapping-case"],
)
def test_a_test_the_executor_would_reject_still_runs(monkeypatch, tmp_path, test_text):
    # Known-bad: identical inputs, but the test errors at the run or setup
    # stage when it runs, which refuses even when identical on both trees;
    # skipping it would drop that refusal.
    b, c = _selection_trees(tmp_path, test_text)
    calls = _record_tests(monkeypatch)
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("identical")
    )
    assert sorted(calls) == sorted([b, c])
    assert report["companion_test_selection"]["skipped"] == 0


def test_a_skipped_test_of_a_module_whose_artifact_changed_refuses(
    monkeypatch, tmp_path
):
    # Byte-identical inputs and a changed compile result: the closure missed
    # a file the engine reads, so the selection cannot be trusted.
    b, c = _selection_trees(tmp_path, "- name: x\n  output: {}\n")
    calls = _record_tests(monkeypatch)
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("changed")
    )
    assert calls == []
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: every input of its companion test is "
        "byte-identical, but its compile result is changed: the input closure "
        "missed a file the engine reads"
    ]


@pytest.mark.parametrize("reads_other", [False, True])
def test_a_run_test_that_reads_outside_its_closure_refuses(
    monkeypatch, tmp_path, reads_other
):
    # The candidate's test file differs, so the test runs on both trees; a
    # read of a tree file outside its closure refuses the selection.
    b, c = _selection_trees(
        tmp_path, "- name: x\n  output: {}\n", "- name: x\n  output: {}\n# c\n"
    )

    def fake(checkout, tree, module, composer=None, owner=None):
        (Path(tree) / module).read_text()
        if reads_other:
            (Path(tree) / "us/statutes/1/other.yaml").read_text()
        return _PASSING

    monkeypatch.setattr(universe, "run_companion_tests", fake)
    monkeypatch.setattr(universe, "is_composition_module", lambda *a, **k: False)
    report = universe.check_companion_tests(
        Path("/engine"), b, c, composer=Path("/c"), report=_report("identical")
    )
    expected = [
        f"us/statutes/1/amount.yaml: its companion test on the {label} tree read "
        "us/statutes/1/other.yaml outside its input closure, so the closure "
        "cannot select tests"
        for label in ("candidate", "base")
    ]
    assert report["refusals"] == (expected if reads_other else [])
    assert (
        "tree_reads" not in _unit(report, "us/statutes/1/amount.yaml")["tests"]["base"]
    )


def test_the_closure_follows_every_named_module_and_the_test_references(tmp_path):
    b, _c = _trees(tmp_path, _closure_files(), {})
    closures = universe._InputClosures(b)
    assert closures.closure("us-tn/statutes/1/tn.yaml") == {
        "us-tn/statutes/1/tn.test.yaml",
        "us-tn/statutes/1/tn.yaml",
        "us/statutes/1/amount.yaml",
        PRIMARY,
    }
    assert closures.closure("us/statutes/9/x.yaml") == {
        "us/statutes/9/x.test.yaml",
        "us/statutes/9/x.yaml",
    }


def _owner_trees(tmp_path):
    """Composition layouts of the owner tests, as (name, base, candidate)."""
    importing = RATE.format(value="0.25").replace(
        "rules:", "imports:\n  - us:statutes/9/s\nrules:"
    )
    layouts = {
        "two-owners": (_d1_files("us:statutes/9/xp#p", "1"), {}),
        "unowned": (_d1_files("us:statutes/9/xp#p", "1", owners=()), {}),
        "owned-on-c": (
            {
                **_d1_files("us:statutes/9/xp#p", "1", owners=("two",)),
                "programs/us/one/fy-2026.yaml": BENEFIT_PROGRAM,
            },
            {PRIMARY: importing},
        ),
        "implicit": (
            _base_files(
                **{
                    "us/statutes/9/xp.yaml": X_PARAMETER,
                    "us/statutes/9/x.yaml": X_IMPLICIT,
                    "programs/us/x-implicit/fy-2026.yaml": X_IMPLICIT_PROGRAM,
                    "programs/us/two/fy-2026.yaml": X_PROGRAM.replace("us/x", "us/two"),
                }
            ),
            {},
        ),
        "unreadable-program": (
            _base_files(
                **{
                    "us/statutes/9/xp.yaml": X_PARAMETER,
                    "us/statutes/9/x.yaml": X_COMPOSITION,
                    "programs/us/x/fy-2026.yaml": MERGE_KEY_PROGRAM,
                    "programs/us/two/fy-2026.yaml": X_PROGRAM.replace("us/x", "us/two"),
                }
            ),
            {},
        ),
    }
    for name, (files, changes) in layouts.items():
        b, c = _trees(tmp_path / name, files, changes)
        yield name, b, c


def test_the_owner_index_gives_the_resolver_answer_for_every_module(
    tools, real_engine, tmp_path
):
    found = {}
    for name, b, c in _owner_trees(tmp_path):
        for label, tree in (("b", b), ("c", c)):
            modules = [
                module
                for module in universe.enumerate_units(tree).modules
                if universe.is_composition_module(tree, module)
            ]
            assert modules, name
            index = universe.composition_owner_index(
                real_engine.root, tree, modules, tools.composer
            )
            for module in modules:
                assert index[module] == universe.composition_owners(
                    real_engine.root, tree, module, tools.composer
                ), (name, label, module)
                found[(name, label, module)] = index[module]
    # The layouts reach every kind of answer: several owners, none, an
    # owner on one tree only, and an owner through an implicit scope.
    assert found[("two-owners", "b", "us/statutes/9/s.yaml")] == [
        "programs/us/one/fy-2026.yaml",
        "programs/us/two/fy-2026.yaml",
    ]
    assert found[("unowned", "b", "us/statutes/9/s.yaml")] == []
    assert found[("owned-on-c", "b", "us/statutes/9/s.yaml")] == [
        "programs/us/two/fy-2026.yaml"
    ]
    assert (
        "programs/us/one/fy-2026.yaml"
        in (found[("owned-on-c", "c", "us/statutes/9/s.yaml")])
    )
    assert found[("unreadable-program", "b", "us/statutes/9/x.yaml")] == [
        "programs/us/two/fy-2026.yaml"
    ]


@pytest.mark.parametrize("when", ["before-its-read", "after-its-read"])
def test_the_owner_index_refuses_a_tree_that_changes_while_it_reads(
    real_engine, tools, tmp_path, monkeypatch, when
):
    b, _c = _trees(tmp_path, _d1_files("us:statutes/9/xp#p", "1"), {})
    from axiom_encode.harness import validator_pipeline as vp

    real = vp._safe_load_unique_keys
    touched = []

    def mutate(text):
        if touched:
            return real(text)
        touched.append(True)
        if when == "before-its-read":
            # The module was stamped before any file is parsed; it changes
            # while the programs are read.
            path = b / "us/statutes/9/s.yaml"
            path.write_text(path.read_text() + "# changed\n")
            return real(text)
        # The first file parsed changes after it was read and parsed: no
        # later read sees it, only the final recheck of every stamp.
        payload = real(text)
        changed = [
            path for path in sorted(b.rglob("*.yaml")) if path.read_text() == text
        ]
        assert changed
        for path in changed:
            path.write_text(text + "# changed\n")
        return payload

    monkeypatch.setattr(vp, "_safe_load_unique_keys", mutate)
    with pytest.raises(universe.UniverseError, match="changed while"):
        universe.composition_owner_index(
            real_engine.root, b, ["us/statutes/9/s.yaml"], tools.composer
        )
