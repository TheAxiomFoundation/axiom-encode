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
    b = (tmp_path / "base" / "rulespec-us").resolve()
    c = (tmp_path / "candidate" / "rulespec-us").resolve()
    _write(b, base)
    shutil.copytree(b, c)
    for relative, text in candidate_changes.items():
        if text is None:
            (c / relative).unlink()
        else:
            _write(c, {relative: text})
    return b, c


def _validate(tools, b: Path, c: Path, declared: set[str]) -> dict:
    units = universe.enumerate_units(b)
    assert universe.enumerate_units(c) == units
    base = universe.run_tree(tools, b, units)
    candidate = universe.run_tree(tools, c, units)
    return universe.compare_trees(
        base, candidate, units, primary=PRIMARY, declared=declared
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
    assert importers == ["cli.py"]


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
    assert any(
        "fy-2026.yaml" in issue and "undeclared" in issue
        for issue in report["refusals"]
    ) or any(item["status"] == "regression" for item in report["units"])


def test_r5_4_program_id_with_whitespace_is_still_a_unit(tools, tmp_path):
    spaced = PROGRAM.replace("program: us-tn/demo", "program: ' us-tn/demo'")
    files = _base_files(**{"programs/nz/demo/fy-2026.yaml": spaced})
    b, c = _trees(tmp_path, files, {PRIMARY: RATE.format(value="0.3")})
    assert "programs/nz/demo/fy-2026.yaml" in universe.enumerate_units(b).programs
    report = _validate(tools, b, c, set())
    assert not report["passed"]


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
        universe.compare_trees(base, partial, units, primary=PRIMARY, declared=set())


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
    return universe.check_companion_tests(engine_checkout, b, c, report)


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


def test_identical_units_do_not_run_their_tests(
    tools, real_engine, tmp_path, monkeypatch
):
    files = _base_files(**{"us/statutes/1/amount.test.yaml": AMOUNT_TEST})
    b, c = _trees(tmp_path, files, {PRIMARY: "# comment\n" + RATE.format(value="0.25")})
    calls = []
    monkeypatch.setattr(
        universe, "run_companion_tests", lambda *args: calls.append(args) or {}
    )
    report = _validate_with_tests(tools, real_engine.root, b, c, set())
    assert report["passed"] and calls == []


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
        declared=set(),
    )
    assert outcome.status == "regression"
    assert outcome.refusals and "fails differently" in outcome.refusals[0]


def test_the_same_failure_of_a_program_refuses_and_of_a_module_does_not():
    same = dict(primary_target="us:statutes/1/rate", declared=set())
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
        declared=set(),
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

    def fake(checkout, tree, module):
        label = "base" if "base" in str(tree) else "candidate"
        calls.append(label)
        return outcomes[label]

    monkeypatch.setattr(universe, "run_companion_tests", fake)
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
    report = universe.check_companion_tests(Path("/engine"), b, c, _report("changed"))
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
    report = universe.check_companion_tests(Path("/engine"), b, c, _report("changed"))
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
        Path("/engine"), b, c, _report("newly-compiles")
    )
    assert report["refusals"] == [
        "us/statutes/1/amount.yaml: companion case x fails on C"
    ]
    assert calls == ["candidate"]


@pytest.mark.parametrize("status", ["identical", "pre-existing-failure", "regression"])
def test_stage_runs_no_test_for_other_statuses(monkeypatch, companion_trees, status):
    b, c = companion_trees
    calls = _fake_tests(monkeypatch, {})
    universe.check_companion_tests(Path("/engine"), b, c, _report(status))
    assert calls == []


def test_units_that_an_entry_outside_the_primary_names_must_stay():
    usd = {"name": "USD", "kind": "currency", "minor_units": 2}
    eur = {"name": "EUR", "kind": "currency", "minor_units": 2}
    entry = {"id": "us:other#x", "name": "x", "unit": "USD"}
    primary_entry = {"id": "us:statutes/1/rate#r", "name": "r", "unit": "EUR"}
    same = dict(primary_target="us:statutes/1/rate", declared={"r"})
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
            checkout_tools, b, c, primary=PRIMARY, declared=set(), workers=1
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


def test_a_refused_report_cannot_be_bound():
    report = dict(_passed_report(), passed=False)
    with pytest.raises(universe.UniverseError, match="refused report"):
        universe.binding_field(
            report,
            base_read_set={},
            candidate_read_set={},
            tools=universe.Tools(Path("/v"), Path("/p"), Path("/c")),
            declared=set(),
        )


def _wired(monkeypatch, calls):
    monkeypatch.setattr(
        universe,
        "run_tree",
        lambda tools, tree, units, workers: calls.append(("run", tree)) or {},
    )
    monkeypatch.setattr(
        universe,
        "compare_trees",
        lambda *a, **k: {"passed": True, "refusals": [], "units": []},
    )
    monkeypatch.setattr(
        universe, "check_companion_tests", lambda *a: calls.append("tests") or a[-1]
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
        tools, b, c, primary=PRIMARY, declared=set(), workers=1
    )
    assert report == {"rechecked": True}
    assert calls == [("run", b), ("run", c), "tests", "recheck"]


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
            tools, b, c, primary=PRIMARY, declared=set(), workers=1
        )
    assert calls == []


def test_validation_needs_the_engine_checkout(tmp_path):
    b, c = _trees(tmp_path, _base_files(), {})
    tools = universe.Tools(Path("/v"), Path("/p"), Path("/c"))
    with pytest.raises(universe.UniverseError, match="checkout is not bound"):
        universe.validate_replacement(
            tools, b, c, primary=PRIMARY, declared=set(), workers=1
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
    units = universe.enumerate_units(b)
    report = _validate(tools, b, c, declared)
    selection = universe.test_selection(b, units, PRIMARY) | universe.test_selection(
        c, units, PRIMARY
    )
    return universe.check_companion_tests(real_engine.root, b, c, report, selection)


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
    units = universe.enumerate_units(b)
    assert "us/statutes/1/doubled.yaml" in universe.test_selection(b, units, PRIMARY)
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
        "us/x.yaml", "module", first, second, primary_target="us:p", declared=set()
    )
    assert outcome.status == "regression"
