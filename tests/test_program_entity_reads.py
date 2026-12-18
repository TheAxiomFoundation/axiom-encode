"""Direct reads across entities in a compiled program artifact.

Every artifact here is synthetic. The shapes follow the compiled program JSON
of the Axiom rules engine: ``program.derived[]`` entries with ``name``,
``entity``, an optional ``id`` and an ``expr`` tree; format 2 adds dated
``versions[].expr`` trees.
"""

from __future__ import annotations

import json

import pytest

from axiom_encode import checks
from axiom_encode import program_entity_reads as reads


def _derived(name):
    return {"kind": "derived", "name": name}


def _input(name):
    return {"kind": "input", "name": name}


def _rule(name, entity, expr, *, module="us-zz:policies/unit", versions=None):
    entry = {"name": name, "entity": entity, "expr": expr}
    if module is not None:
        entry["id"] = f"{module}#{name}"
    if versions is not None:
        entry["versions"] = versions
    return entry


def _artifact(*derived):
    return {"artifact_format_version": 2, "program": {"derived": list(derived)}}


def _unit_income(entity="Household", module="us-zz:policies/unit"):
    return _rule(
        "unit_gross_income",
        entity,
        {"kind": "add", "items": [_input("earned"), _input("unearned")]},
        module=module,
    )


def _person_test(read="unit_gross_income"):
    return _rule(
        "person_within_limit",
        "Person",
        {
            "kind": "comparison",
            "left": _derived(read),
            "op": "lte",
            "right": {"kind": "literal", "value": {"kind": "integer", "value": 100}},
        },
        module="us-zz:policies/person",
    )


# --- known bad -----------------------------------------------------------------


def test_person_rule_that_reads_a_household_rule_directly_is_found():
    found = reads.find_cross_entity_reads(_artifact(_unit_income(), _person_test()))

    assert [item.to_dict() for item in found] == [
        {
            "reader": "person_within_limit",
            "reader_entity": "Person",
            "reader_module": "us-zz:policies/person",
            "read": "unit_gross_income",
            "read_entity": "Household",
            "read_module": "us-zz:policies/unit",
            "reached_by_outputs": None,
            "via": [],
        }
    ]


def test_household_rule_that_reads_a_payment_rule_directly_is_found():
    # A State module fills a federal name on a finer entity; the federal
    # household rule reads the name with no aggregate.
    payment = _rule("allowable_care_expense", "Payment", _input("billed_amount"))
    household = _rule(
        "net_income",
        "Household",
        {
            "kind": "sub",
            "left": _input("gross"),
            "right": _derived("allowable_care_expense"),
        },
        module="us:regulations/unit",
    )

    found = reads.find_cross_entity_reads(_artifact(payment, household))

    assert [(item.reader, item.read, item.read_entity) for item in found] == [
        ("net_income", "allowable_care_expense", "Payment")
    ]


def test_read_that_only_a_dated_version_holds_is_found():
    person = _rule(
        "person_within_limit",
        "Person",
        _input("person_fact"),
        versions=[
            {"effective_from": "0001-01-01", "expr": _input("person_fact")},
            {"effective_from": "2026-03-01", "expr": _derived("unit_gross_income")},
        ],
    )

    found = reads.find_cross_entity_reads(_artifact(_unit_income(), person))

    assert [(item.reader, item.read) for item in found] == [
        ("person_within_limit", "unit_gross_income")
    ]


def _scalar(name, read):
    return _rule(
        name,
        reads.SCALAR_ENTITY,
        {
            "kind": "mul",
            "left": _derived(read),
            "right": {"kind": "literal", "value": {"kind": "integer", "value": 2}},
        },
    )


def test_person_read_of_a_household_rule_through_a_scalar_rule_is_found():
    # The engine evaluates the Scalar rule, and the household rule behind it,
    # on the person record.
    found = reads.find_cross_entity_reads(
        _artifact(
            _unit_income(),
            _scalar("doubled_income", "unit_gross_income"),
            _person_test("doubled_income"),
        )
    )

    assert [
        (item.reader, item.reader_entity, item.read, item.read_entity, item.via)
        for item in found
    ] == [
        (
            "person_within_limit",
            "Person",
            "unit_gross_income",
            "Household",
            ("doubled_income",),
        )
    ]
    issue = reads.cross_entity_read_issues(
        _artifact(
            _unit_income(),
            _scalar("doubled_income", "unit_gross_income"),
            _person_test("doubled_income"),
        )
    )[0]
    assert "through the `Scalar` rule(s) `doubled_income`, with no relation" in issue
    assert "on the `Person` record" in issue


def test_read_through_two_scalar_rules_names_both():
    found = reads.find_cross_entity_reads(
        _artifact(
            _unit_income(),
            _scalar("doubled_income", "unit_gross_income"),
            _scalar("quadrupled_income", "doubled_income"),
            _person_test("quadrupled_income"),
        )
    )

    assert [item.via for item in found] == [("quadrupled_income", "doubled_income")]


def test_scalar_rules_that_read_each_other_end_the_walk():
    found = reads.find_cross_entity_reads(
        _artifact(
            _scalar("first", "second"),
            _scalar("second", "first"),
            _person_test("first"),
        )
    )

    assert found == []


def test_rule_of_the_program_spec_is_named_as_such():
    found = reads.find_cross_entity_reads(
        _artifact(_unit_income(module=None), _person_test())
    )

    assert found[0].read_module == reads.PROGRAM_SPEC_MODULE


def test_read_beside_a_relation_aggregate_is_still_direct():
    household = _rule(
        "household_total",
        "Household",
        {
            "kind": "add",
            "items": [
                {
                    "kind": "sum_related",
                    "relation": "us-zz:policies/unit#relation.member_of_household",
                    "current_slot": 1,
                    "related_slot": 0,
                    "value": _derived("person_amount"),
                    "where": None,
                },
                _derived("person_amount"),
            ],
        },
    )
    person = _rule("person_amount", "Person", _input("amount"))

    found = reads.find_cross_entity_reads(_artifact(household, person))

    assert [(item.reader, item.read) for item in found] == [
        ("household_total", "person_amount")
    ]


# --- known good ----------------------------------------------------------------


def test_read_of_a_rule_on_the_same_entity_is_not_found():
    assert not reads.find_cross_entity_reads(
        _artifact(_unit_income("Person"), _person_test())
    )


def test_scalar_rule_is_never_reported_as_a_reader():
    # Household -> Scalar -> Household computes on the household record. The
    # Scalar rule has no record of its own, so its read is no finding.
    household = _rule(
        "unit_over_limit",
        "Household",
        _derived("doubled_income"),
    )

    assert not reads.find_cross_entity_reads(
        _artifact(
            _unit_income(), _scalar("doubled_income", "unit_gross_income"), household
        )
    )
    assert not reads.find_cross_entity_reads(
        _artifact(_unit_income(), _scalar("doubled_income", "unit_gross_income"))
    )


def test_read_of_a_scalar_rule_is_not_found():
    assert not reads.find_cross_entity_reads(
        _artifact(_unit_income(reads.SCALAR_ENTITY), _person_test())
    )


@pytest.mark.parametrize("field", ["value", "where"])
def test_read_through_a_relation_aggregate_is_not_found(field):
    aggregate = {
        "kind": "sum_related" if field == "value" else "count_related",
        "relation": "us-zz:policies/unit#relation.member_of_household",
        "current_slot": 1,
        "related_slot": 0,
        "where": None,
    }
    aggregate[field] = {
        "kind": "comparison",
        "left": _derived("person_amount"),
        "op": "gt",
        "right": {"kind": "literal", "value": {"kind": "integer", "value": 0}},
    }
    household = _rule("household_total", "Household", aggregate)
    person = _rule("person_amount", "Person", _input("amount"))

    assert not reads.find_cross_entity_reads(_artifact(household, person))


def test_input_of_the_same_name_as_a_reader_is_not_a_derived_read():
    person = _rule("person_within_limit", "Person", _input("unit_gross_income"))

    assert not reads.find_cross_entity_reads(_artifact(_unit_income(), person))


def test_name_declared_on_two_entities_is_not_decided():
    # Both declarations differ from the reader's entity: no choice of one of
    # them can make the read look like a same-entity read.
    twin = _rule("unit_gross_income", "Payment", _input("earned"))

    assert not reads.find_cross_entity_reads(
        _artifact(_unit_income(), twin, _person_test())
    )


def test_reader_declared_on_two_entities_is_not_decided():
    twin = _rule("person_within_limit", "Household", _derived("unit_gross_income"))

    assert not reads.find_cross_entity_reads(
        _artifact(_unit_income(), _person_test(), twin)
    )


def test_read_of_a_name_the_program_does_not_define_is_not_found():
    assert not reads.find_cross_entity_reads(_artifact(_person_test("elsewhere")))


# --- outputs -------------------------------------------------------------------


def _program_with_two_branches():
    reached_reader = _rule(
        "benefit", "Household", {"kind": "add", "items": [_derived("care_cost")]}
    )
    care_cost = _rule("care_cost", "Payment", _input("billed_amount"))
    return _artifact(_unit_income(), _person_test(), reached_reader, care_cost)


def test_outputs_keep_only_the_reads_that_they_reach():
    artifact = _program_with_two_branches()

    every = reads.find_cross_entity_reads(artifact)
    reached = reads.find_cross_entity_reads(artifact, ["benefit"])

    assert {item.reader for item in every} == {"benefit", "person_within_limit"}
    assert [(item.reader, item.reached_by_outputs) for item in reached] == [
        ("benefit", True)
    ]


def test_output_reaches_a_reader_through_a_relation_aggregate():
    output = _rule(
        "household_count",
        "Household",
        {
            "kind": "count_related",
            "relation": "us-zz:policies/unit#relation.member_of_household",
            "current_slot": 1,
            "related_slot": 0,
            "where": _derived("person_within_limit"),
        },
    )
    artifact = _artifact(_unit_income(), _person_test(), output)

    reached = reads.find_cross_entity_reads(artifact, ["household_count"])

    assert [item.reader for item in reached] == ["person_within_limit"]


def test_output_that_the_program_does_not_define_is_an_error():
    with pytest.raises(reads.ProgramArtifactError, match="`missing_output`"):
        reads.find_cross_entity_reads(_program_with_two_branches(), ["missing_output"])


# --- typed issue, registry, artifact shape ---------------------------------------


def test_issue_carries_the_declared_check_and_both_sides():
    issues = reads.cross_entity_read_issues(_artifact(_unit_income(), _person_test()))

    assert len(issues) == 1
    issue = issues[0]
    assert issue.check == "program:entity/cross-entity-read"
    assert str(issue).startswith("[program:entity] `person_within_limit`")
    assert "`Person`" in issue and "`Household`" in issue
    assert issue.subject.rule == "person_within_limit"
    assert issue.subject.module == "us-zz:policies/person"
    assert issue.expected == "unit_gross_income on Person"
    assert issue.found == "unit_gross_income on Household (us-zz:policies/unit)"


def test_check_is_declared_in_the_registry():
    declared = checks.load_checks()["program:entity/cross-entity-read"]

    assert "axiom_encode.program_entity_reads" in checks.CHECK_MODULES
    assert (
        declared.site == "axiom_encode/program_entity_reads.py:cross_entity_read_issues"
    )


def test_check_is_report_only_and_cannot_refuse_by_a_generic_path():
    """Fails when the check becomes blocking.

    Before the check may refuse, the programs on rulespec-us main must be
    clean of its findings and a PR must declare `Validation effect: tighten`.
    """
    from axiom_encode.harness.encodebench_stages import (
        report_only_stages,
        stage_for_check,
    )

    check_id = "program:entity/cross-entity-read"
    declared = checks.load_checks()[check_id]
    issues = reads.cross_entity_read_issues(_artifact(_unit_income(), _person_test()))

    assert declared.enforcement == checks.ADVISORY
    assert check_id in checks.advisory_check_ids()
    assert issues and all(checks.issue_is_advisory(issue) for issue in issues)
    blocking, advisory = checks.partition_by_enforcement(issues)
    assert blocking == []
    assert advisory == issues
    assert stage_for_check(check_id, gate=declared.gate) in report_only_stages()


@pytest.mark.parametrize(
    "artifact, message",
    [
        ([], "not a JSON object"),
        ({}, "no `program` object"),
        ({"program": {}}, "no `derived` list"),
        ({"program": {"derived": ["x"]}}, "entry 0 is not an object"),
        ({"program": {"derived": [{"name": "a"}]}}, "no `entity` string"),
        ({"program": {"derived": [{"entity": "Person"}]}}, "no `name` string"),
    ],
)
def test_artifact_of_another_shape_is_refused(artifact, message):
    with pytest.raises(reads.ProgramArtifactError, match=message):
        reads.find_cross_entity_reads(artifact)


# --- command ---------------------------------------------------------------------


def _write(tmp_path, artifact):
    path = tmp_path / "compiled.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def test_command_exits_1_and_prints_each_finding(tmp_path, capsys):
    path = _write(tmp_path, _program_with_two_branches())

    code = reads.run_program_entity_reads(["--artifact", str(path)])

    out = capsys.readouterr().out
    assert code == 1
    assert out.count("[program:entity]") == 2
    assert out.rstrip().endswith("program-entity-reads: 2 finding(s)")


def test_command_exits_0_without_a_finding(tmp_path, capsys):
    path = _write(tmp_path, _artifact(_unit_income("Person"), _person_test()))

    assert reads.run_program_entity_reads(["--artifact", str(path)]) == 0
    assert "0 finding(s)" in capsys.readouterr().out


def test_command_json_report_and_output_filter(tmp_path, capsys):
    path = _write(tmp_path, _program_with_two_branches())

    code = reads.run_program_entity_reads(
        ["--artifact", str(path), "--output", "benefit", "--json"]
    )

    report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert report["schema"] == "axiom-encode/program-entity-reads/v1"
    assert report["check"] == "program:entity/cross-entity-read"
    assert report["outputs"] == ["benefit"]
    assert [item["reader"] for item in report["findings"]] == ["benefit"]


@pytest.mark.parametrize("content", ["{", json.dumps({"program": {}})])
def test_command_exits_2_on_an_artifact_it_cannot_read(tmp_path, capsys, content):
    path = tmp_path / "compiled.json"
    path.write_text(content, encoding="utf-8")

    assert reads.run_program_entity_reads(["--artifact", str(path)]) == 2
    assert capsys.readouterr().err.startswith("program-entity-reads: ")


def test_command_exits_2_on_a_missing_file_and_an_unknown_output(tmp_path, capsys):
    assert reads.run_program_entity_reads(["--artifact", str(tmp_path / "no")]) == 2
    path = _write(tmp_path, _program_with_two_branches())
    assert (
        reads.run_program_entity_reads(["--artifact", str(path), "--output", "no"]) == 2
    )
    assert "`no`" in capsys.readouterr().err


def test_entrypoint_dispatches_the_command(tmp_path, monkeypatch, capsys):
    from axiom_encode import entrypoint

    path = _write(tmp_path, _artifact(_unit_income(), _person_test()))
    monkeypatch.setattr(
        "sys.argv", ["axiom-encode", "program-entity-reads", "--artifact", str(path)]
    )

    assert entrypoint.main() == 1
    assert "1 finding(s)" in capsys.readouterr().out
