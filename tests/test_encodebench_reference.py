"""EncodeBench reference set: frozen file, rule kind, audit, rows, runner helpers."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.harness import encodebench_cli, evals
from axiom_encode.harness.encodebench_facts import QUEUE_OUTCOME_CLASSES
from axiom_encode.harness.encodebench_local_ab import read_local_run
from axiom_encode.harness.encodebench_reference import (
    ReferenceError,
    UnitOutcome,
    _version_key,
    append_ledger,
    attempt_record,
    audit_module,
    build_run,
    check_manifest,
    classify_module,
    compare_rows,
    fold_row,
    load_reference,
    previous_row,
    read_ledger,
    site_run_record,
    source_person_names,
    stored_outcomes,
    write_records,
)
from axiom_encode.harness.pre_encode_gate import GateSource, evaluate_pre_encode_gate
from axiom_encode.harness.surrounding_context import IncompleteContext
from tests.environment_assertions import hides_environment

REPO = Path(__file__).resolve().parent.parent
REFERENCE = REPO / "benchmarks" / "encodebench_reference_v1.expect.yaml"
MANIFEST = REPO / "benchmarks" / "encodebench_reference_v1.yaml"
RUNNER = REPO / "scripts" / "encodebench_reference" / "run_reference.py"


@pytest.fixture(scope="module")
def reference():
    return load_reference(REFERENCE)


def _write_reference(tmp_path: Path, mutate) -> Path:
    data = yaml.safe_load(REFERENCE.read_text())
    mutate(data)
    path = tmp_path / "ref.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _rule(name, formula, kind="derived", dtype="Judgment", effective="2026-01-01"):
    return {
        "name": name,
        "kind": kind,
        "dtype": dtype,
        "versions": [{"effective_from": effective, "formula": formula}],
    }


# -- the frozen file ---------------------------------------------------------------


def test_committed_reference_is_valid_and_matches_the_manifest(reference):
    assert reference.suite == "encodebench-reference-v1"
    assert len(reference.units) == 40
    check_manifest(reference, MANIFEST)
    kinds = {u["kind"] for u in reference.units}
    assert kinds == {
        "computed_rule",
        "parameter_table",
        "count_threshold",
        "duty_control",
        "example_control",
    }
    assert {u["program"] for u in reference.units} == {
        "snap",
        "ssi",
        "tanf",
        "medicaid",
    }
    pins = reference.pins
    assert pins["attempt_budget"] == 1 and pins["mode"] == "repo-augmented"
    assert len(pins["policy"]["commit"]) == 40


def test_reference_holds_no_source_text(reference):
    # Expectations carry ids, numbers and short name patterns only.
    for unit in reference.units:
        for condition in unit["expect"].get("conditions") or []:
            for pattern in condition["any_of"]:
                assert len(pattern) <= 40, pattern
        assert len(unit.get("note") or "") <= 90


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda d: d["units"][0].update(extra=1), "unknown keys"),
        (lambda d: d["units"][0]["expect"].update(computed=False), "control unit"),
        (
            lambda d: d["units"].append(copy.deepcopy(d["units"][0])),
            "repeats",
        ),
        (lambda d: d["pins"].update(attempt_budget=2), "one attempt"),
        (
            lambda d: d["units"][2].pop("cause_refs"),
            "cause_refs",
        ),
        (
            lambda d: d["units"][0]["expect"]["values"][0].update(comparators=["=>"]),
            "unknown",
        ),
    ],
)
def test_reference_refuses_malformed_files(tmp_path, mutate, message):
    with pytest.raises(ReferenceError, match=message):
        load_reference(_write_reference(tmp_path, mutate))


def test_manifest_order_must_match(tmp_path, reference):
    text = MANIFEST.read_text()
    first, second = reference.citations[0], reference.citations[1]
    swapped = text.replace(first, "@@").replace(second, first).replace("@@", second)
    path = tmp_path / "manifest.yaml"
    path.write_text(swapped)
    with pytest.raises(ReferenceError, match="order"):
        check_manifest(reference, path)


# -- rule kind ------------------------------------------------------------------------


def test_classify_module_kinds():
    substantive = {"rules": [_rule("allowance_allowed", "a and b")]}
    duty = {"rules": [_rule("expense_verification_required", "a")]}
    mixed = {"rules": substantive["rules"] + duty["rules"]}
    assert classify_module(substantive)["class"] == "substantive"
    assert classify_module(duty)["class"] == "duty_only"
    assert classify_module(mixed)["class"] == "mixed"
    assert classify_module({"rules": []})["class"] == "other"
    table = {"rules": [_rule("limit", "3000", kind="parameter", dtype="Money")]}
    assert classify_module(table)["class"] == "substantive"
    read_duty = {
        "rules": [
            _rule("expense_verification_required", "a"),
            _rule("allowed", "expense_verification_required and b"),
        ]
    }
    assert classify_module(read_duty)["class"] == "substantive"


def test_example_rules_from_person_names_in_the_source():
    source = "Example one. Then Dana pays rent. Since Dana pays, she is eligible."
    assert source_person_names(source) == frozenset({"dana"})
    module = {"rules": [_rule("dana_is_eligible", "true and a")]}
    assert classify_module(module, source)["class"] == "example"
    assert classify_module({"rules": [_rule("sample_case", "a")]})["class"] == "example"


# -- audit ---------------------------------------------------------------------------


def _unit(reference, citation):
    return reference.unit(citation)


def test_audit_catches_a_left_out_bullet(reference):
    unit = _unit(
        reference, "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-4"
    )
    four = [
        _rule(
            "shared_residence_allowed", "verified and shares_residence_and_utilities"
        ),
        _rule(
            "nonparticipant_housing_allowed", "verified and shares_housing_with_others"
        ),
        _rule("monthly_payment_allowed", "pays_and_receives_monthly_payment"),
    ]
    findings = audit_module({"rules": four}, unit)
    assert [f["id"] for f in findings] == ["separate_units_shared_meter"]
    five = four + [_rule("meter_allowed", "incurs and shares_meter_with_other_units")]
    assert audit_module({"rules": five}, unit) == []
    # A declared input that no formula reads does not count.
    declared = {"inputs": [{"name": "shares_meter"}], "rules": four}
    assert [f["id"] for f in audit_module(declared, unit)] == [
        "separate_units_shared_meter"
    ]


def test_audit_values_and_comparators(reference):
    unit = _unit(reference, "us/regulation/7/273/24/c/1")
    good = {
        "rules": [
            _rule("lower_age", "18", kind="parameter", dtype="Integer"),
            _rule("upper_age", "55", kind="parameter", dtype="Integer"),
            _rule("age_exempt", "age < lower_age or age >= upper_age"),
        ]
    }
    assert audit_module(good, unit) == []
    no_comparator = copy.deepcopy(good)
    no_comparator["rules"][2]["versions"][0]["formula"] = "lower_age + upper_age == age"
    assert {f["check"] for f in audit_module(no_comparator, unit)} == {
        "comparator_missing"
    }
    missing = copy.deepcopy(good)
    missing["rules"][1]["versions"][0]["formula"] = "65"
    checks = {(f["check"], f["id"]) for f in audit_module(missing, unit)}
    assert ("value_missing", "upper_age") in checks
    literal = {"rules": [_rule("age_exempt", "age < 18 or age >= 55")]}
    assert audit_module(literal, unit) == []


def test_audit_tables_dates_and_invented_values(reference):
    unit = _unit(
        reference, "us-az/manual/des/faa6/na-net-monthly-income-standard/block-1"
    )
    values = unit["expect"]["values"]
    fy26 = values[0]["all_of"] + values[1]["any_of"]
    fy27 = values[2]["all_of"] + values[3]["any_of"]
    rule = {
        "name": "net_standard",
        "kind": "parameter",
        "dtype": "Money",
        "versions": [
            {"effective_from": "2025-10-01", "formula": " ".join(map(str, fy26))},
            {"effective_from": "2026-10-01", "formula": " ".join(map(str, fy27))},
        ],
    }
    assert audit_module({"rules": [rule]}, unit) == []
    partial = copy.deepcopy(rule)
    partial["versions"] = partial["versions"][:1]
    checks = {(f["check"], f["id"]) for f in audit_module({"rules": [partial]}, unit)}
    assert ("value_missing", "fy2027_sizes") in checks
    assert ("effective_date_missing", "2026-10-01") in checks
    # FY2026 amounts under the FY2027 date only: tied to the wrong version.
    shifted = copy.deepcopy(rule)
    shifted["versions"] = [
        {"effective_from": "2025-10-01", "formula": "0"},
        {"effective_from": "2026-10-01", "formula": " ".join(map(str, fy26 + fy27))},
    ]
    checks = {(f["check"], f["id"]) for f in audit_module({"rules": [shifted]}, unit)}
    assert ("value_missing", "fy2026_sizes") in checks
    assert ("value_missing", "fy2027_sizes") not in checks


def test_audit_controls(reference):
    example = _unit(
        reference, "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-21"
    )
    encoded = {"rules": [_rule("sua_eligible", "heats_with_wood and cost > 50")]}
    assert [(f["check"], f["id"]) for f in audit_module(encoded, example)] == [
        ("control_encoded", "example_control"),
        ("invented_value", "50"),
    ]
    duty = {"rules": [_rule("utility_verification_required", "a")]}
    assert audit_module(duty, example) == []
    # The example's persons, read from the source text, make an example module.
    source = (
        "Example. Then Dana heats with wood. Since Dana pays, the allowance applies."
    )
    persons = {"rules": [_rule("dana_gets_allowance", "dana_heats_with_wood")]}
    assert [f["check"] for f in audit_module(persons, example, source)] == [
        "control_encoded"
    ]
    # A duty control: staff duties only are right; a program rule is not.
    duty_unit = next(u for u in reference.units if u["kind"] == "duty_control")
    assert audit_module(duty, duty_unit) == []
    assert [f["check"] for f in audit_module(encoded, duty_unit)] == ["control_encoded"]
    # A control is correct only when nothing substantive passed and no finding.
    outcome = UnitOutcome(
        citation=example["citation"], kind="example_control", status="ok"
    )
    outcome.gate_pass, outcome.module_class = True, "example"
    outcome.findings = audit_module(persons, example, source)
    assert outcome.correct is False
    outcome.findings, outcome.module_class = [], "duty_only"
    assert outcome.correct is True


def test_audit_conditions_read_parameters_and_deferred_outputs(reference):
    unit = _unit(
        reference, "us-az/manual/des/faa5/na-medical-expenses-and-deduction/block-6"
    )
    deferred = {
        "module": {
            "deferred_outputs": [
                {"output": "us-az:manuals/x/block-6#assistant_allotment_amount"}
            ]
        },
        "rules": [
            _rule("assistant_meals_allowed", "provides_two_or_more_meals and employs"),
            _rule("medical_before_dependent_care", "dependent_care_after_medical"),
        ],
    }
    assert audit_module(deferred, unit) == []
    federal = _unit(reference, "us/regulation/7/273/9/a/2")
    codes = {
        "rules": [
            _rule(
                "standard", "{AK: 1, HI: 2, other: 3}", kind="parameter", dtype="Money"
            )
        ]
    }
    assert audit_module(codes, federal) == []


def test_audit_computed_unit_without_a_rule(reference):
    unit = _unit(reference, "us/statute/42/1382b/a/12")
    duty = {"rules": [_rule("account_verification_required", "a")]}
    assert [f["check"] for f in audit_module(duty, unit)] == [
        "no_substantive_rule",
        "condition_missing",
    ]


# -- rows ----------------------------------------------------------------------------


def _outcomes(reference, passing: set[str], *, measured=None, findings=None):
    out = []
    for unit in reference.units:
        citation = unit["citation"]
        outcome = UnitOutcome(citation=citation, kind=unit["kind"], status="refused")
        if measured is not None and citation not in measured:
            outcome.status = "missing"
        elif citation in passing:
            outcome.status = "ok"
            outcome.gate_pass = True
            outcome.reviewer_yes = True
            outcome.module_class = "substantive"
            if findings and citation in findings:
                outcome.findings = [
                    {"check": "condition_missing", "id": "x", "detail": ""}
                ]
        outcome.attempts = int(outcome.status != "missing")
        outcome.wall_seconds = 240.0 if outcome.attempts else 0.0
        out.append(outcome)
    return out


def _row(reference, outcomes, version, origin="run", *, commit="c" * 40, rep=""):
    return fold_row(
        reference,
        outcomes,
        origin=origin,
        encoder={"version": version, "commit": commit},
        run_date="2026-12-19",
        run_id=f"{origin}-{version}{rep}",
        manifest_sha256="m" * 64,
    )


def test_row_counts_and_paired_comparison(reference):
    computed = [u["citation"] for u in reference.units if u["expect"]["computed"]]
    control = [
        u["citation"] for u in reference.units if u["expect"]["computed"] is False
    ]
    old = _row(reference, _outcomes(reference, set(computed[:5])), "0.2.2446")
    new_pass = set(computed[:12]) | {control[0]}
    new = _row(
        reference,
        _outcomes(reference, new_pass, findings={computed[11], control[0]}),
        "0.2.2461",
    )
    assert new["gate_passes"] == 13 and new["wrong_passes"] == 2
    assert new["controls"]["refused_correctly"] == len(control) - 1
    assert new["correct"] == 11 + len(control) - 1
    cmp = compare_rows(old, new)
    assert cmp["gate_pass"]["fixed"] == 8 and cmp["gate_pass"]["broken"] == 0
    assert cmp["correct"]["fixed"] == 6 and cmp["correct"]["broken"] == 1
    assert 0 < cmp["correct"]["mcnemar_exact_p"] < 1
    assert new["minutes"] == 160.0


def test_stored_rows_pair_only_measured_units(reference):
    measured = set(reference.citations[:21])
    stored = _row(
        reference,
        _outcomes(reference, set(reference.citations[:4]), measured=measured),
        "0.2.2446",
        origin="stored",
    )
    run = _row(
        reference, _outcomes(reference, set(reference.citations[:6])), "0.2.2461"
    )
    assert stored["units_measured"] == 21
    assert compare_rows(stored, run)["gate_pass"]["paired_units"] == 21
    # An audit-unmeasured gate pass pairs on the gate, not on correct.
    unread = _outcomes(reference, set(reference.citations[:6]))
    unread[0].audit_unmeasured = True
    later = _row(reference, unread, "0.2.2470")
    cmp = compare_rows(run, later)
    assert cmp["gate_pass"]["paired_units"] == 40
    assert cmp["correct"]["paired_units"] == 39
    with pytest.raises(ReferenceError, match="local-unsigned"):
        site_run_record(run, published="2026-12-19")
    with pytest.raises(ReferenceError, match="not measured"):
        site_run_record(stored, published="2026-12-19", publish_local_unsigned=True)
    site = site_run_record(run, published="2026-12-19", publish_local_unsigned=True)
    assert site["evidence"] == "local-unsigned" and site["label"].startswith("local")
    assert site["kind"] == "suite-run" and site["gate_pass"] == {
        "successes": 6,
        "n": 40,
    }
    assert sum(site["stage_profile"].values()) == 34
    assert (
        site["suite"]["unit_set_sha256"]
        == hashlib.sha256("\n".join(sorted(reference.citations)).encode()).hexdigest()
    )


@pytest.mark.parametrize(
    "status, gate, module_class, correct",
    [
        ("refused", False, None, True),
        ("non_computational", False, None, True),
        ("deferred_only", False, None, True),
        ("error", False, None, False),
        ("timeout", False, None, False),
        ("ok", True, "duty_only", True),
        ("ok", True, "substantive", False),
    ],
)
def test_control_correct_needs_a_refusal(status, gate, module_class, correct):
    outcome = UnitOutcome(citation="x", kind="duty_control", status=status)
    outcome.gate_pass = gate
    outcome.module_class = module_class
    assert outcome.correct is correct


def test_version_key_refuses_non_numeric_versions():
    assert _version_key("0.2.2446") < _version_key("0.2.2461")
    with pytest.raises(ReferenceError, match="numeric"):
        _version_key("0.2.2446rc1")


def test_ledger_previous_row_and_duplicates(tmp_path, reference):
    ledger = tmp_path / "ledger.jsonl"
    stored = _row(reference, _outcomes(reference, set()), "0.2.2446", origin="stored")
    run_old = _row(reference, _outcomes(reference, set()), "0.2.2446")
    append_ledger(ledger, stored)
    append_ledger(ledger, run_old)
    with pytest.raises(ReferenceError, match="already has"):
        append_ledger(ledger, stored)
    new = _row(reference, _outcomes(reference, set()), "0.2.2461")
    prev = previous_row(read_ledger(ledger), new)
    assert prev["origin"] == "run" and prev["encoder"]["version"] == "0.2.2446"
    assert previous_row(read_ledger(ledger), stored) is None


def test_ledger_key_is_the_encoder_commit_and_the_run_id(tmp_path, reference):
    ledger = tmp_path / "ledger.jsonl"
    empty = _outcomes(reference, set())
    for rep in ("-r1", "-r2"):  # two runs of one encoder are two rows
        append_ledger(ledger, _row(reference, empty, "0.2.2479", rep=rep))
    with pytest.raises(ReferenceError, match="already has run"):
        append_ledger(ledger, _row(reference, empty, "0.2.2479", rep="-r2"))
    with pytest.raises(ReferenceError, match="one run is one encoder"):
        append_ledger(
            ledger, _row(reference, empty, "0.2.2479", rep="-r2", commit="d" * 40)
        )
    assert len(read_ledger(ledger)) == 2


def test_the_previous_row_is_the_most_complete_run(reference):
    empty = _outcomes(reference, set())
    few = _outcomes(reference, set(), measured=set(reference.citations[:3]))
    rows = [
        _row(reference, empty, "0.2.2461", rep="-r1"),
        _row(reference, empty, "0.2.2461", rep="-r2"),
        _row(reference, few, "0.2.2461", rep="-r3"),
    ]
    new = _row(reference, empty, "0.2.2479")
    assert previous_row(rows, new)["run_id"] == "run-0.2.2461-r2"
    new["comparison"] = compare_rows(rows[1], new)
    site = site_run_record(new, published="2026-12-24", publish_local_unsigned=True)
    assert site["reference"]["comparison"]["previous"] == {
        "version": "0.2.2461",
        "origin": "run",
    }


def test_a_kit_row_is_a_previous_row_only_by_name(tmp_path, reference):
    ledger = tmp_path / "ledger.jsonl"
    empty = _outcomes(reference, set())
    append_ledger(ledger, _row(reference, empty, "0.2.2461"))
    append_ledger(ledger, _row(reference, empty, "0.2.2479", origin="kit"))
    rows = read_ledger(ledger)
    new = _row(reference, empty, "0.2.2490")
    assert previous_row(rows, new)["run_id"] == "run-0.2.2461"
    named = previous_row(rows, new, run_id="kit-0.2.2479")
    compared = compare_rows(named, new)
    assert compared["cross_origin"] is True
    assert compared["previous"]["run_id"] == "kit-0.2.2479"
    with pytest.raises(ReferenceError, match="no run"):
        previous_row(rows, new, run_id="kit-0.2.2480")
    with pytest.raises(ReferenceError, match="no installed runtime"):
        site_run_record(named, published="2026-12-24", publish_local_unsigned=True)
    new["comparison"] = compared
    with pytest.raises(ReferenceError, match="compared with a kit arm"):
        site_run_record(new, published="2026-12-24", publish_local_unsigned=True)


def test_records_that_the_reader_refuses_are_not_written(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text("kept\n")
    with pytest.raises(ValueError):
        write_records(path, [{"kind": "attempt"}])
    assert path.read_text() == "kept\n"
    assert [p.name for p in tmp_path.iterdir()] == ["records.jsonl"]


# -- stored queue attempts -------------------------------------------------------------


def _queue_row(reference, citation, tmp_path, **over):
    module = tmp_path / f"{citation.replace('/', '-')}.yaml"
    module.write_text(yaml.safe_dump({"rules": [_rule("x_allowed", "a and b")]}))
    pins = reference.pins
    row = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "citation": citation,
        "encoder_version": "0.2.2446",
        "corpus_ref": pins["corpus"]["commit"],
        "policy_repo_head": "h" * 40,
        "engine_ref": pins["rules_engine"]["commit"],
        "model": pins["runner"]["model"],
        "attempt": 1,
        "run_name": "q1-batch",
        "run_id": "enc-"
        + hashlib.sha256(repr(sorted(over.items())).encode()).hexdigest()[:8],
        "feedback_source_attempt": None,
        "sibling_overlay": [],
        "target_exists_in_policy_repo": False,
        "outcome": "clean_candidate",
        "status": "standalone_validated",
        "compile": "yes",
        "ci": "yes",
        "generalist_review": "yes",
        "candidate_path": str(module),
        "candidate_sha256": hashlib.sha256(module.read_bytes()).hexdigest(),
        "started_utc": "2026-12-19T01:00:00Z",
        "wall_s": 200,
        "validation_failure_counts": {},
    }
    row.update(over)
    return row


def test_stored_outcomes_apply_the_pins(tmp_path, reference):
    tree = reference.pins["policy"]["tree"]
    cits = reference.citations
    rows = [
        _queue_row(reference, cits[0], tmp_path),
        _queue_row(reference, cits[1], tmp_path, sibling_overlay=["x"]),
        _queue_row(reference, cits[2], tmp_path, corpus_ref="0" * 40),
        _queue_row(reference, cits[3], tmp_path, attempt=2),
        _queue_row(reference, cits[4], tmp_path, candidate_sha256="0" * 64),
        _queue_row(
            reference, cits[5], tmp_path, outcome="refused", generalist_review="absent"
        ),
        _queue_row(
            reference,
            cits[6],
            tmp_path,
            outcome="infra_error",
            infra_kind="rate_limit",
            started_utc="2026-12-19T00:00:00Z",
        ),
        # The queue numbers the retry after an infra attempt as attempt 2.
        _queue_row(reference, cits[6], tmp_path, attempt=2),
        _queue_row(reference, cits[7], tmp_path, candidate_sha256=None),
        # A retry after a refusal is not a first measurement.
        _queue_row(reference, cits[8], tmp_path, outcome="refused"),
        _queue_row(reference, cits[8], tmp_path, attempt=2, run_id="enc-retry"),
        # An infra attempt in another run folder does not admit attempt 2 here.
        _queue_row(
            reference,
            cits[9],
            tmp_path,
            run_name="q0-other",
            outcome="infra_error",
            infra_kind="rate_limit",
        ),
        _queue_row(reference, cits[9], tmp_path, attempt=2, run_id="enc-x"),
        # Records without an encoder call are notes, also on the pins.
        *(
            _queue_row(reference, cits[9], tmp_path, outcome=outcome, run_name=outcome)
            for outcome, kind in QUEUE_OUTCOME_CLASSES.items()
            if kind == "note"
        ),
        # A row of an old schema with an unknown outcome is left out.
        {"schema": "old/v0", "citation": cits[0], "outcome": "legacy_name"},
    ]
    outcomes, meta = stored_outcomes(
        rows, reference, encoder_version="0.2.2446", policy_tree_of=lambda _c: tree
    )
    by = {o.citation: o for o in outcomes}
    assert by[cits[0]].gate_pass and by[cits[0]].module_class == "substantive"
    assert by[cits[1]].status == "missing" and by[cits[2]].status == "missing"
    assert by[cits[3]].status == "missing"
    # A gate pass whose module changed or has no digest: audit not measured.
    for c in (cits[4], cits[7]):
        assert by[c].gate_pass and by[c].audit_unmeasured and by[c].correct is None
        assert by[c].findings == []
    assert by[cits[5]].status == "refused" and not by[cits[5]].gate_pass
    assert by[cits[8]].status == "refused"
    assert by[cits[9]].status == "missing"
    # The earlier infra attempt is skipped; the measured retry counts.
    assert by[cits[6]].status == "ok" and by[cits[6]].gate_pass
    assert meta["left_out"] == {
        "pin:overlay": 1,
        "pin:corpus": 1,
        "pin:attempt": 3,
        "infra": 2,
        "note": 3,
    }
    none, _ = stored_outcomes(
        rows, reference, encoder_version="0.2.2446", policy_tree_of=lambda _c: "0" * 40
    )
    assert all(o.status == "missing" for o in none)


# -- run folder -> records -------------------------------------------------------------


def _make_run(
    tmp_path,
    reference,
    citation,
    *,
    signal=False,
    tests=True,
    metrics_extra=None,
    code=0,
):
    run_dir = tmp_path / "run"
    state = {
        "encoder_version": "0.2.2461",
        "encoder_commit": "a" * 40,
        "codex_bin_sha256": reference.pins["runner"]["cli_sha256"],
        "engine_commit": reference.pins["rules_engine"]["commit"],
        "policy_commit": reference.pins["policy"]["commit"],
        "reference_sha256": reference.sha256,
        "suite_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
    }
    run_dir.mkdir()
    (run_dir / "freeze.json").write_text(
        json.dumps({"run_id": "reference-test", "state": state})
    )
    slug = citation.replace("/", "-")
    attempt = (
        run_dir
        / ("attempts-infra" if signal else "attempts")
        / (slug + (".1" if signal else ""))
    )
    (attempt / "generated").mkdir(parents=True)
    module = attempt / "generated" / "unit.yaml"
    module.write_text(
        yaml.safe_dump({"rules": [_rule("account_excluded", "account and a")]})
    )
    if tests:
        (attempt / "generated" / "unit.test.yaml").write_text("- name: case\n")
    (attempt / "timing.json").write_text(
        json.dumps(
            {
                "start_local": "2026-12-19T02:00:00-0500",
                "wall_s": 230.0,
                "exit_code": code,
                "timed_out_outer": False,
                "rate_auth_signals": ["status 429"] if signal else [],
            }
        )
    )
    metrics = {
        "compile_pass": True,
        "compile_issues": [],
        "ci_pass": True,
        "ci_issues": [],
        "ungrounded_numeric_count": 0,
        "generalist_review_pass": True,
        "generalist_review_score": 8.0,
        **(metrics_extra or {}),
    }
    (attempt / "eval-results.json").write_text(
        json.dumps(
            [
                {
                    "metrics": metrics,
                    "output_file": str(module),
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "cache_read_tokens": 0,
                }
            ]
        )
    )
    return run_dir


def test_build_run_writes_valid_records(tmp_path, reference):
    citation = "us/statute/42/1382b/a/12"
    run_dir = _make_run(tmp_path, reference, citation)
    texts = {c: f"text of {c}" for c in reference.citations}
    run = build_run(run_dir, reference, MANIFEST, texts)
    write_records(run_dir / "records.jsonl", run.records)
    local = read_local_run(run_dir / "records.jsonl")
    attempts = [r for r in local.records if r["kind"] == "attempt"]
    assert len(attempts) == 1 and attempts[0]["exit"]["status"] == "ok"
    assert len(local.records) == 40
    outcome = {o.citation: o for o in run.outcomes}[citation]
    assert outcome.gate_pass and outcome.reviewer_yes and outcome.correct


@pytest.mark.parametrize(
    "options,status,gate",
    [
        ({"tests": False}, "error", False),
        ({"metrics_extra": {"deferred_only": True}}, "deferred_only", False),
        (
            {
                "metrics_extra": {
                    "non_computational": {"outcome": "non_computational", "kind": "x"}
                },
                "code": 1,
            },
            None,
            False,
        ),
    ],
)
def test_build_run_maps_validator_statuses(tmp_path, reference, options, status, gate):
    from axiom_encode.harness.non_computational import NON_COMPUTATIONAL_KINDS

    if "non_computational" in (options.get("metrics_extra") or {}):
        kind = sorted(NON_COMPUTATIONAL_KINDS)[0]
        options["metrics_extra"]["non_computational"]["kind"] = kind
        status = "non_computational"
    citation = "us/statute/42/1382b/a/12"
    run_dir = _make_run(tmp_path, reference, citation, **options)
    texts = {c: f"text of {c}" for c in reference.citations}
    run = build_run(run_dir, reference, MANIFEST, texts)
    write_records(run_dir / "records.jsonl", run.records)
    outcome = {o.citation: o for o in run.outcomes}[citation]
    assert outcome.status == status and outcome.gate_pass is gate


def test_build_run_infra_attempt_is_not_a_measurement(tmp_path, reference):
    citation = "us/statute/42/1382b/a/12"
    run_dir = _make_run(tmp_path, reference, citation, signal=True)
    texts = {c: f"text of {c}" for c in reference.citations}
    run = build_run(run_dir, reference, MANIFEST, texts)
    outcome = {o.citation: o for o in run.outcomes}[citation]
    assert outcome.status == "infra" and outcome.correct is None
    row = _row(reference, run.outcomes, "0.2.2461")
    assert row["infra_attempts"] == 1 and row["units_measured"] == 0


def _stop(run_dir, citation, *, mode="enforce", source=True, sql=None, **timing):
    """The folder of an attempt that the encoder's own gate recorder ended."""
    attempt = run_dir / "attempts" / citation.replace("/", "-")
    (attempt / "generated").mkdir(parents=True)
    gate = evaluate_pre_encode_gate(
        GateSource(citation, citation, "A household must apply.") if source else None,
        mode=mode,
        repealed_reason=None if source else "repealed",
        incomplete_context=IncompleteContext("us/a/page", 99_999),
    )
    args = SimpleNamespace(
        citation=citation, backend="codex", db=attempt / "encodings.db", sync=False
    )
    with pytest.raises(SystemExit) as ended:
        cli._record_pre_encode_gate_block(
            args, gate, model="m", live_run=SimpleNamespace(finish=lambda *_a, **_k: 0)
        )
    if sql:
        with sqlite3.connect(attempt / "encodings.db") as connection:
            connection.execute(sql)
    (attempt / "eval-results.json").write_text("[]")
    values = {
        "start_local": "2026-12-19T02:00:00-0500",
        "wall_s": 6.0,
        "exit_code": ended.value.code,
        "timed_out_outer": False,
        "model_calls": 0,
        "rate_auth_signals": [],
    }
    (attempt / "timing.json").write_text(json.dumps({**values, **timing}))
    return attempt


@pytest.fixture
def no_run_log(monkeypatch):
    monkeypatch.setenv("AXIOM_ENCODE_DISABLE_RUN_LOG", "1")


def test_a_stop_before_a_model_call_is_no_attempt(tmp_path, reference, no_run_log):
    passing = "us/statute/42/1382b/a/12"
    stopped = next(c for c in reference.citations if c != passing)
    run_dir = _make_run(tmp_path, reference, passing)
    _stop(run_dir, stopped)
    texts = {c: f"text of {c}" for c in reference.citations}
    run = build_run(run_dir, reference, MANIFEST, texts)
    write_records(run_dir / "records.jsonl", run.records)
    outcome = {o.citation: o for o in run.outcomes}[stopped]
    assert outcome.status == "context_incomplete" and outcome.correct is None
    assert outcome.attempts == outcome.infra_attempts == 0
    assert outcome.note.startswith("context_incomplete: the other blocks of this")
    row = _row(reference, run.outcomes, "0.2.2461")
    assert row["context_incomplete"] == 1
    assert row["units_measured"] == row["attempts"] == row["gate_passes"] == 1
    # The unit is out of the pair whichever of the two rows has the stop.
    other = _row(reference, _outcomes(reference, {passing}), "0.2.2470")
    for pair in (compare_rows(row, other), compare_rows(other, row)):
        assert pair["gate_pass"]["paired_units"] == pair["correct"]["paired_units"] == 1


@pytest.mark.parametrize(
    "options, status",
    [
        ({"exit_code": 0}, "error"),
        ({"exit_code": -9, "timed_out_outer": True}, "timeout"),
        ({"model_calls": 1}, "error"),
        ({"mode": "report"}, "error"),  # the finding is not enforced
        ({"source": False}, "error"),  # stopped by another check
        ({"sql": "update encoding_runs set generation_attempt_count = 1"}, "error"),
        ({"sql": "update encoding_runs set generation_attempt_count = null"}, "error"),
        ({"sql": "update encoding_runs set citation = 'us/other'"}, "error"),
        ({"sql": "update encoding_runs set outcome_json = '{'"}, "error"),
        ({"sql": "update encoding_runs set outcome_json = null"}, "error"),
        ({"sql": "insert into encoding_runs (id) values ('second')"}, "error"),
        ({"sql": "delete from encoding_runs"}, "error"),
        ({"sql": "drop table encoding_runs"}, "error"),
        (
            {
                "sql": "update encoding_runs set outcome_json = replace(outcome_json, "
                "'pre_encode_blocked', 'standalone_failed')"
            },
            "error",
        ),
        ({"rate_auth_signals": ["status 429"]}, "infra"),
    ],
)
def test_a_stop_without_the_full_proof_stays_an_error(
    tmp_path, reference, no_run_log, options, status
):
    citation = "us/statute/42/1382b/a/12"
    attempt = _stop(tmp_path, citation, **options)
    record, _ = attempt_record(
        attempt, unit_obj={"citation": citation}, common={}, attempt=1
    )
    assert record["kind"] == "attempt" and record["exit"]["status"] == status


def test_a_failed_encode_with_an_attempt_stays_an_error(
    tmp_path, reference, no_run_log
):
    citation = "us/statute/42/1382b/a/12"
    attempt = _stop(tmp_path, citation)
    build = {"unit_obj": {"citation": citation}, "common": {}, "attempt": 1}
    assert attempt_record(attempt, **build)[0]["kind"] == "note"
    # An EvalResult means that a model was called, whatever the database says.
    results = attempt / "eval-results.json"
    results.write_text(json.dumps([{"metrics": None, "error": "no artifact"}]))
    assert attempt_record(attempt, **build)[0]["exit"]["status"] == "error"
    results.write_text("[]")
    (attempt / "encodings.db").unlink()
    assert attempt_record(attempt, **build)[0]["exit"]["status"] == "error"
    assert not (attempt / "encodings.db").exists()


def test_cli_reference_folds_a_run_with_stops(
    tmp_path, reference, monkeypatch, no_run_log, capsys
):
    """A stop is final: only a unit that never ran makes the row partial."""
    passing, never_run, *stopped = reference.citations
    run_dir = _make_run(tmp_path, reference, passing)
    for citation in stopped:
        _stop(run_dir, citation)
    monkeypatch.setattr(
        encodebench_cli,
        "load_corpus_texts",
        lambda _p, wanted: {c: f"text of {c}" for c in wanted},
    )
    ledger = tmp_path / "ledger.jsonl"
    argv = ["reference", "--reference", str(REFERENCE), "--ledger", str(ledger)]
    argv += ["--suite-manifest", str(MANIFEST), "--corpus", str(tmp_path)]
    argv += ["--run-dir", str(run_dir)]
    assert encodebench_cli.main(argv) != 0
    assert "1 units are not measured yet" in capsys.readouterr().err
    _stop(run_dir, never_run)
    capsys.readouterr()
    # only the starts are open now: this test has no corpus release
    assert encodebench_cli.main(argv) != 0
    assert "the starts are not measured" in capsys.readouterr().err
    assert encodebench_cli.main([*argv, "--allow-partial"]) == 0
    assert json.loads(capsys.readouterr().out)["context_incomplete"] == 39
    (row,) = read_ledger(ledger)
    assert row["units_measured"] == 1
    with pytest.raises(ReferenceError, match="39 units were not measured"):
        site_run_record(row, published="2026-12-19", publish_local_unsigned=True)


def test_cli_reference_folds_a_run(tmp_path, reference, monkeypatch):
    citation = "us/statute/42/1382b/a/12"
    run_dir = _make_run(tmp_path, reference, citation)
    monkeypatch.setattr(
        encodebench_cli,
        "load_corpus_texts",
        lambda _p, wanted: {c: f"text of {c}" for c in wanted},
    )
    ledger = tmp_path / "ledger.jsonl"
    argv = [
        "reference",
        "--reference",
        str(REFERENCE),
        "--suite-manifest",
        str(MANIFEST),
        "--run-dir",
        str(run_dir),
        "--corpus",
        str(tmp_path),
        "--ledger",
        str(ledger),
    ]
    assert encodebench_cli.main(argv) != 0  # a partial run row is refused
    assert not ledger.exists()
    code = encodebench_cli.main(argv + ["--allow-partial"])
    assert code == 0
    rows = read_ledger(ledger)
    assert rows[0]["gate_passes"] == 1 and rows[0]["origin"] == "run"


# -- runner helpers ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("run_reference", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_runner_queue_guard(runner, monkeypatch):
    import argparse

    args = argparse.Namespace(queue_dir=None, share_login=False, concurrency=1)
    monkeypatch.setattr(runner, "queue_processes", lambda: ["runner_parallel.py --x"])
    with pytest.raises(SystemExit, match="queue process"):
        runner.queue_check(args)
    args.share_login = True
    assert runner.queue_check(args)["queue_processes"] == 1
    args.concurrency = 3
    with pytest.raises(SystemExit, match="concurrency"):
        runner.queue_check(args)
    monkeypatch.setattr(runner, "queue_processes", lambda: [])
    args.share_login, args.concurrency = False, 4
    assert runner.queue_check(args)["queue_mode"] == "idle"


def test_runner_pause_window(runner, monkeypatch, tmp_path):
    import argparse

    args = argparse.Namespace(queue_dir=str(tmp_path), share_login=False, concurrency=3)
    (tmp_path / "PAUSE").write_text("PAUSE\n")
    monkeypatch.setattr(runner, "queue_processes", lambda: ["./fallback_chain_v2.sh 9"])
    assert runner.queue_check(args)["queue_mode"] == "pause_window"
    # The batch runner does not read PAUSE: alive between encodes, no window.
    monkeypatch.setattr(
        runner,
        "queue_processes",
        lambda: ["./fallback_chain_v2.sh 9", "python -I runner_parallel.py --x"],
    )
    with pytest.raises(SystemExit, match="PAUSE window"):
        runner.queue_check(args)
    (tmp_path / "PAUSE").write_text("PAUSE soon\n")
    monkeypatch.setattr(runner, "queue_processes", lambda: ["./fallback_chain_v2.sh 9"])
    with pytest.raises(SystemExit, match="PAUSE window"):
        runner.queue_check(args)


def test_runner_rate_signals_read_error_channels_only(runner, tmp_path):
    (tmp_path / "calls.json").write_text(
        json.dumps([{"error": "HTTP 429 Too Many Requests"}])
    )
    (tmp_path / "console.log").write_text("finding: the rate limit of 20 hours\n")
    assert runner.rate_auth_signals(tmp_path) == ["http 429", "too many requests"]


@pytest.fixture(params=["auth.json", "auth.lock"])
def codex_stop(request, tmp_path, monkeypatch):
    """The encoder's own line for a Codex login it could not use."""
    home = tmp_path / "codex-home"
    home.mkdir()
    (home / "auth.json").write_text('{"tokens": {"refresh_token": "made-up"}}')
    if request.param == "auth.lock":
        (home / "auth.lock").mkdir()
    target = tmp_path / "eval-home"
    if request.param == "auth.json":
        target.mkdir()
        (target / "auth.json").touch()
    monkeypatch.setenv("CODEX_HOME", str(home))
    with pytest.raises(evals.CodexLoginLinkError, match=request.param) as stopped:
        evals._prepare_codex_eval_home(target)
    return str(stopped.value)


def test_runner_reads_a_codex_stop_at_the_start_of_a_line_only(
    runner, tmp_path, codex_stop
):
    console = tmp_path / "console.log"
    console.write_text(f"finding: {codex_stop}\n")
    assert runner.rate_auth_signals(tmp_path) == []
    console.write_text(f"Runner: codex\n{codex_stop}\n")
    assert runner.rate_auth_signals(tmp_path) == ["codex was not started"]


def test_a_codex_stop_is_not_a_measurement(
    runner, reference, tmp_path, monkeypatch, codex_stop
):
    """The run stops, keeps no measured attempt, and a resume runs the unit again."""
    args, _ = _attempt_args(runner, tmp_path, None)
    run_dir = Path(args.run_dir)
    run_dir.mkdir()
    state = {
        "encoder_version": "0.2.2495",
        "encoder_commit": "a" * 40,
        "codex_bin_sha256": reference.pins["runner"]["cli_sha256"],
        "engine_commit": reference.pins["rules_engine"]["commit"],
        "policy_commit": reference.pins["policy"]["commit"],
        "reference_sha256": reference.sha256,
        "suite_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
    }
    (run_dir / "freeze.json").write_text(
        json.dumps({"run_id": "reference-test", "state": state})
    )
    monkeypatch.setattr(runner, "current_state", lambda _args, _pins: state)
    monkeypatch.setattr(runner, "subscription_check", lambda _args: None)
    monkeypatch.setattr(
        runner, "queue_check", lambda _a: {"queue_processes": 0, "queue_mode": "idle"}
    )
    monkeypatch.setattr(runner.signal, "signal", lambda *_args: None)
    started = []
    real = subprocess.Popen

    @hides_environment
    def fake(cmd, *a, **kw):
        if any(str(part).endswith("wrapper.py") for part in cmd):
            started.append(cmd[cmd.index("encode") + 1])
            # The wrapper dumps its empty result list when the encode stops.
            script = 'echo "[]" > eval-results.json; echo "$1" >&2; exit 1'
            cmd = ["/bin/sh", "-c", script, "sh", codex_stop]
        return real(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", fake)
    first, second = reference.citations[:2]
    argv = ["run", "--runtime", args.runtime, "--run-dir", args.run_dir]
    argv += ["--corpus", "c", "--engine", "e", "--policy-repo", "p"]
    argv += ["--tmp-root", args.tmp_root, "--only", f"{first},{second}"]

    assert runner.main(argv) == 3
    assert started == [first]
    assert list((run_dir / "attempts").iterdir()) == []
    assert runner.main(argv) == 3
    assert started == [first, first]

    texts = {c: f"text of {c}" for c in reference.citations}
    run = build_run(run_dir, reference, MANIFEST, texts)
    outcome = {o.citation: o for o in run.outcomes}[first]
    assert outcome.status == "infra" and outcome.correct is None
    assert outcome.infra_attempts == 2
    exits = [r["exit"] for r in run.records if r["kind"] == "attempt"]
    assert [e["infra_kind"] for e in exits] == ["setup", "setup"]


def test_runner_prepare_policy_is_deterministic(runner, tmp_path):
    def repo(path):
        path.mkdir()
        subprocess.run(["git", "init", "-q", str(path)], check=True)
        (path / ".axiom").mkdir()
        (path / ".axiom" / "toolchain.toml").write_text(
            '[toolchain]\nrelease = "old"\n'
        )
        subprocess.run(["git", "-C", str(path), "add", "."], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(path),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-q",
                "-m",
                "base",
            ],
            check=True,
            env={
                "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
                "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
                "PATH": "/usr/bin:/bin",
            },
        )
        return path

    first = repo(tmp_path / "a")
    base = subprocess.run(
        ["git", "-C", str(first), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (first / ".axiom" / "toolchain.toml").write_text('[toolchain]\nrelease = "new"\n')
    subprocess.run(["git", "-C", str(first), "add", "."], check=True)
    tree = subprocess.run(
        ["git", "-C", str(first), "write-tree"], capture_output=True, text=True
    ).stdout.strip()
    subprocess.run(["git", "-C", str(first), "reset", "-q", "--hard"], check=True)
    pins = {
        "pins": {
            "policy": {
                "base_commit": base,
                "tree": tree,
                "commit": None,
                "pin_patch": {".axiom/toolchain.toml": {"release": "new"}},
            }
        }
    }
    commit = runner.prepare_policy(first, pins)
    second = repo(tmp_path / "b")
    assert runner.prepare_policy(second, pins) == commit
    pins["pins"]["policy"]["tree"] = "0" * 40
    third = repo(tmp_path / "c")
    with pytest.raises(SystemExit, match="not the pinned tree"):
        runner.prepare_policy(third, pins)


def test_runner_guard_refuses_a_failed_pgrep(runner, monkeypatch):
    real = subprocess.run

    @hides_environment
    def fake(cmd, *a, **kw):
        if cmd[0] == "pgrep":
            return subprocess.CompletedProcess(cmd, 2, "", "pgrep: bad")
        return real(cmd, *a, **kw)

    monkeypatch.setattr(runner.subprocess, "run", fake)
    with pytest.raises(SystemExit, match="pgrep failed"):
        runner.queue_processes()


def test_runner_guard_leaves_out_its_own_attempts(runner):
    child = subprocess.Popen(["/bin/sleep", "30"], start_new_session=True)
    try:
        import os

        assert child.pid in runner._descendants(os.getpid())
    finally:
        child.kill()
        child.wait()


def test_runner_lock_refuses_a_second_run(runner, tmp_path):
    held = runner.lock_run_dir(tmp_path / "run")
    try:
        with pytest.raises(SystemExit, match="another run"):
            runner.lock_run_dir(tmp_path / "run")
    finally:
        held.close()
    runner.lock_run_dir(tmp_path / "run").close()


def test_runner_refuses_bad_window_options(runner, tmp_path):
    base = ["run", "--runtime", "r", "--run-dir", str(tmp_path / "run")]
    base += ["--corpus", "c", "--engine", "e", "--policy-repo", "p"]
    with pytest.raises(SystemExit, match="min-start"):
        runner.main(base + ["--min-start", "-1"])
    with pytest.raises(SystemExit, match="deadline"):
        runner.main(base + ["--deadline", "1"])


def test_runner_signal_group_ignores_a_gone_group(runner, monkeypatch):
    for error in (PermissionError, ProcessLookupError):

        def boom(_pid, _sig, error=error):
            raise error()

        monkeypatch.setattr(runner.os, "killpg", boom)
        runner._signal_group(12345, 9)


def _attempt_args(runner, tmp_path, deadline):
    import argparse

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    (runtime / "signing-trust-roots.json").write_text(
        json.dumps(
            {
                "corpus_release_ed25519_public_key": "k",
                "apply_ed25519_public_key": "k",
                "eval_ed25519_public_key": "k",
            }
        )
    )
    args = argparse.Namespace(
        runtime=str(runtime),
        run_dir=str(tmp_path / "run"),
        tmp_root=str(tmp_path / "tmp"),
        corpus="c",
        engine="e",
        policy_repo="p",
        deadline=deadline,
        share_login=False,
    )
    frozen = {"run_id": "r", "state": {"encoder_version": "v", "encoder_commit": "c"}}
    return args, frozen


def _sleeping_popen(monkeypatch, ignore_term=False):
    real = subprocess.Popen

    @hides_environment
    def fake(cmd, *a, **kw):
        if any(str(part).endswith("wrapper.py") for part in cmd):
            cmd = (
                ["/bin/sh", "-c", "trap '' TERM; /bin/sleep 30"]
                if ignore_term
                else ["/bin/sleep", "30"]
            )
        return real(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", fake)


def test_runner_deadline_cuts_and_moves_the_attempt_aside(
    runner, tmp_path, monkeypatch
):
    import time

    # The attempt ignores SIGTERM: the cut runs the 10 s grace, then SIGKILL.
    _sleeping_popen(monkeypatch, ignore_term=True)
    args, frozen = _attempt_args(runner, tmp_path, time.time() + 1.5)
    citation = runner.units(runner.load_pins())[0]
    started = time.time()
    assert runner.run_attempt(args, runner.load_pins(), frozen, citation, {}) is None
    assert time.time() - started < 20
    run_dir = Path(args.run_dir)
    slug = runner.unit_slug(citation)
    assert not (run_dir / "attempts" / slug).exists()
    aborted = list((run_dir / "attempts-aborted").iterdir())
    assert len(aborted) == 1 and aborted[0].name.startswith(slug + ".")
    assert not (aborted[0] / "timing.json").exists()


def test_runner_stop_signal_stops_running_attempts(runner, tmp_path, monkeypatch):
    import threading
    import time

    _sleeping_popen(monkeypatch)
    args, frozen = _attempt_args(runner, tmp_path, None)
    citation = runner.units(runner.load_pins())[0]
    result = {}
    worker = threading.Thread(
        target=lambda: result.update(
            timing=runner.run_attempt(args, runner.load_pins(), frozen, citation, {})
        )
    )
    try:
        worker.start()
        for _ in range(100):
            if runner.LIVE:
                break
            time.sleep(0.05)
        assert runner.LIVE
        runner.stop_live_attempts()
        worker.join(timeout=20)
        assert not worker.is_alive()
        assert result["timing"] is None and not runner.LIVE
        assert (Path(args.run_dir) / "attempts-aborted").exists()
        # No new attempt starts after the stop.
        assert (
            runner.run_attempt(args, runner.load_pins(), frozen, citation, {}) is None
        )
    finally:
        runner.ABORT.clear()
