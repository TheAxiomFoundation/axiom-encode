"""EncodeBench reference set: frozen file, rule kind, audit, rows, runner helpers."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import encodebench_cli
from axiom_encode.harness.encodebench_local_ab import read_local_run
from axiom_encode.harness.encodebench_reference import (
    ReferenceError,
    UnitOutcome,
    append_ledger,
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
                assert len(pattern) <= 24, pattern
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
    example = _unit(
        reference, "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-21"
    )
    encoded = {"rules": [_rule("sua_eligible", "heats_with_wood and cost > 50")]}
    assert [f["check"] for f in audit_module(encoded, example)] == ["control_encoded"]
    duty = {"rules": [_rule("utility_verification_required", "a")]}
    assert audit_module(duty, example) == []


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


def _row(reference, outcomes, version, origin="run"):
    return fold_row(
        reference,
        outcomes,
        origin=origin,
        encoder={"version": version, "commit": "c" * 40},
        run_date="2026-12-19",
        run_id=f"r-{version}",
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
    with pytest.raises(ReferenceError, match="not measured"):
        site_run_record(stored, published="2026-12-19")
    site = site_run_record(run, published="2026-12-19")
    assert site["kind"] == "suite-run" and site["gate_pass"] == {
        "successes": 6,
        "n": 40,
    }
    assert sum(site["stage_profile"].values()) == 34
    assert (
        site["suite"]["unit_set_sha256"]
        == hashlib.sha256("\n".join(sorted(reference.citations)).encode()).hexdigest()
    )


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
    ]
    outcomes, meta = stored_outcomes(
        rows, reference, encoder_version="0.2.2446", policy_tree_of=lambda _c: tree
    )
    by = {o.citation: o for o in outcomes}
    assert by[cits[0]].gate_pass and by[cits[0]].module_class == "substantive"
    assert by[cits[1]].status == "missing" and by[cits[2]].status == "missing"
    assert by[cits[3]].status == "missing"
    assert by[cits[4]].findings[0]["check"] == "module_unreadable"
    assert by[cits[5]].status == "refused" and not by[cits[5]].gate_pass
    assert meta["left_out"] == {"pin:overlay": 1, "pin:corpus": 1, "pin:attempt": 1}
    none, _ = stored_outcomes(
        rows, reference, encoder_version="0.2.2446", policy_tree_of=lambda _c: "0" * 40
    )
    assert all(o.status == "missing" for o in none)


# -- run folder -> records -------------------------------------------------------------


def _make_run(tmp_path, reference, citation, *, signal=False):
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
    (attempt / "timing.json").write_text(
        json.dumps(
            {
                "start_local": "2026-12-19T02:00:00-0500",
                "wall_s": 230.0,
                "exit_code": 0,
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


def test_build_run_infra_attempt_is_not_a_measurement(tmp_path, reference):
    citation = "us/statute/42/1382b/a/12"
    run_dir = _make_run(tmp_path, reference, citation, signal=True)
    texts = {c: f"text of {c}" for c in reference.citations}
    run = build_run(run_dir, reference, MANIFEST, texts)
    outcome = {o.citation: o for o in run.outcomes}[citation]
    assert outcome.status == "infra" and outcome.correct is None
    row = _row(reference, run.outcomes, "0.2.2461")
    assert row["infra_attempts"] == 1 and row["units_measured"] == 0


def test_cli_reference_folds_a_run(tmp_path, reference, monkeypatch):
    citation = "us/statute/42/1382b/a/12"
    run_dir = _make_run(tmp_path, reference, citation)
    monkeypatch.setattr(
        encodebench_cli,
        "load_corpus_texts",
        lambda _p, wanted: {c: f"text of {c}" for c in wanted},
    )
    ledger = tmp_path / "ledger.jsonl"
    code = encodebench_cli.main(
        [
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
    )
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
    assert runner.queue_check(args)["queue_processes"] == 0


def test_runner_rate_signals_read_error_channels_only(runner, tmp_path):
    (tmp_path / "calls.json").write_text(
        json.dumps([{"error": "HTTP 429 Too Many Requests"}])
    )
    (tmp_path / "console.log").write_text("finding: the rate limit of 20 hours\n")
    assert runner.rate_auth_signals(tmp_path) == ["http 429", "too many requests"]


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
