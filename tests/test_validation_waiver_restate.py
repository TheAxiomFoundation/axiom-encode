"""`validation-waivers restate`: proven text-only restates, and what it refuses."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.validation_waiver_restate import (
    EXIT_LEFT_FOR_APPROVAL,
    EXIT_PROVEN,
    EXIT_REFUSED,
    TRANSFORMS_SCHEMA,
    RestateRefused,
    fingerprint_canonical_outcome,
    load_audit_records,
    parse_transforms,
    restate,
)
from axiom_encode.validation_waivers import (
    canonicalize_outcome,
    fingerprint_outcome,
    load_validation_waivers_bytes,
)

HINT = " The excerpt must be an exact span of `src/a` that states what it proves."
FAMILY = "Proof source evidence not found: "
OLD_A = FAMILY + "rule `a` proof atom 0 does not appear in `src/a`."
OLD_B = FAMILY + "rule `b` proof atom 1 does not appear in `src/a`."
OTHER = "Source scope mismatch: rule `a` cites `src/b`."

TRANSFORM = {
    "name": "excerpt-hint",
    "reference": "the change that appended the excerpt hint",
    "applies_to": "^Proof source evidence not found: ",
    "delete": r" The excerpt must be an exact span of `[^`]*` that states what it proves\.$",
}


def _transforms(*items: dict) -> bytes:
    return json.dumps(
        {"schema": TRANSFORMS_SCHEMA, "transforms": list(items or (TRANSFORM,))}
    ).encode()


def _outcome(issues: list[str], *, companion_failures=()) -> tuple[dict, str]:
    passed = not issues and not companion_failures
    validate = {
        "passed": not issues,
        "validators": {
            "ci": {
                "passed": not issues,
                "issues": issues,
                "error": issues[0] if issues else None,
            }
        },
    }
    companion = {
        "present": True,
        "passed": not companion_failures,
        "path": "m.test.yaml",
        "cases": 2,
        "failures": list(companion_failures),
    }
    outcome = json.loads(canonicalize_outcome(validate, companion))
    assert passed == (outcome["validate"]["passed"] and outcome["companion"]["passed"])
    return outcome, fingerprint_outcome(validate, companion)


def _record(path: str, expected: str, issues: list[str], **kwargs) -> dict:
    outcome, fingerprint = _outcome(issues, **kwargs)
    return {
        "path": path,
        "kind": "active",
        "passed": not issues and not kwargs.get("companion_failures"),
        "fingerprint": fingerprint,
        "outcome": outcome,
        "expected_fingerprint": expected,
        "success": False,
    }


def _fp(issues: list[str], **kwargs) -> str:
    return _outcome(issues, **kwargs)[1]


def _entry(path: str, fingerprint: str, *, pending: str | None = None) -> str:
    text = (
        f'  "{path}":\n'
        "    active:\n"
        f'      fingerprint: "{fingerprint}"\n'
        '      owner: "@owner"\n'
        '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
        '      expires: "2027-03-08"\n'
    )
    if pending is not None:
        text += (
            "    pending:\n"
            f'      fingerprint: "{pending}"\n'
            '      owner: "@owner"\n'
            '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
            '      expires: "2027-03-08"\n'
        )
    return text


def _ledger(*entries: str) -> bytes:
    return (
        "# header comment\nvalidate_failures:  # burn-down\n" + "".join(entries)
    ).encode()


def _run(ledger: bytes, records: list[dict], transforms: bytes = b""):
    return restate(
        ledger,
        {record["path"]: record for record in records},
        parse_transforms(transforms or _transforms()),
    )


def test_canonical_outcome_fingerprint_equals_the_audit_fingerprint():
    outcome, fingerprint = _outcome(
        [OLD_B, OLD_A],
        companion_failures=[{"case": "c", "file": "m.test.yaml", "message": "x"}],
    )
    assert fingerprint_canonical_outcome(outcome) == fingerprint


def test_appended_text_is_restated_and_every_other_byte_stays():
    old_a, old_same = _fp([OLD_A, OLD_B]), _fp([OTHER])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old_a),
        "  # a comment between entries\n",
        _entry("us/statutes/same.yaml", old_same),
    )
    drifted = _record("us/statutes/a.yaml", old_a, [OLD_A + HINT, OLD_B])
    plan, out = _run(
        ledger, [drifted, _record("us/statutes/same.yaml", old_same, [OTHER])]
    )

    assert [item.path for item in plan.restated] == ["us/statutes/a.yaml"]
    assert (
        plan.same == ("us/statutes/same.yaml",) and not plan.left and not plan.retired
    )
    assert out == ledger.replace(old_a.encode(), drifted["fingerprint"].encode())
    assert plan.deletions == {"excerpt-hint": 1}


def test_a_record_with_one_added_finding_is_not_restated():
    old = _fp([OLD_A])
    ledger = _ledger(_entry("us/statutes/a.yaml", old))
    plan, out = _run(
        ledger, [_record("us/statutes/a.yaml", old, [OLD_A + HINT, OTHER])]
    )

    assert not plan.restated and out == ledger
    assert (
        plan.left[0][0] == "us/statutes/a.yaml"
        and "added, removed or" in plan.left[0][1]
    )


def test_a_record_with_one_removed_finding_is_not_restated():
    old = _fp([OLD_A, OLD_B])
    ledger = _ledger(_entry("us/statutes/a.yaml", old))
    plan, out = _run(ledger, [_record("us/statutes/a.yaml", old, [OLD_A + HINT])])

    assert not plan.restated and out == ledger and len(plan.left) == 1


def test_a_finding_changed_in_undeclared_text_is_not_restated():
    old = _fp([OLD_A])
    ledger = _ledger(_entry("us/statutes/a.yaml", old))
    changed = OLD_A.replace("atom 0", "atom 2") + HINT
    plan, out = _run(ledger, [_record("us/statutes/a.yaml", old, [changed])])

    assert not plan.restated and out == ledger and len(plan.left) == 1


def test_a_drift_without_declared_text_is_left():
    old = _fp([OLD_A])
    plan, _ = _run(
        _ledger(_entry("us/statutes/a.yaml", old)),
        [_record("us/statutes/a.yaml", old, [OLD_B])],
    )

    assert plan.left == (
        (
            "us/statutes/a.yaml",
            "the fingerprint drifted and no declared text is present",
        ),
    )


def test_a_transform_that_also_matches_another_message_refuses_the_run():
    wide = dict(TRANSFORM, delete=r" cites `[^`]*`\.$")
    old_a, old_other = _fp([OLD_A]), _fp([OTHER])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old_a), _entry("us/statutes/o.yaml", old_other)
    )
    records = [
        _record("us/statutes/a.yaml", old_a, [OLD_A + HINT]),
        _record("us/statutes/o.yaml", old_other, [OTHER]),
    ]

    with pytest.raises(RestateRefused, match="outside its declared family"):
        _run(ledger, records, _transforms(wide))


def test_a_transform_that_matches_companion_text_refuses_the_run():
    failure = {"case": "c", "file": "m.test.yaml", "message": "got" + HINT}
    old = _fp([OLD_A], companion_failures=[failure])
    ledger = _ledger(_entry("us/statutes/a.yaml", old))
    record = _record("us/statutes/a.yaml", old, [OLD_A], companion_failures=[failure])

    with pytest.raises(RestateRefused, match="companion-test text"):
        _run(ledger, [record])


def test_a_transform_that_deletes_a_whole_message_refuses_the_run():
    whole = dict(TRANSFORM, delete=r"^Proof source evidence not found: .*$")
    old = _fp([OLD_A])
    with pytest.raises(RestateRefused, match="deletes a whole message"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, [OLD_A + HINT])],
            _transforms(whole),
        )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"delete": "x*"}, "empty string"),
        ({"applies_to": ".*"}, "every message"),
        ({"delete": "("}, "not a regular expression"),
        ({"name": "Bad Name"}, "invalid or repeated"),
        ({"reference": " "}, "reference must name"),
        ({"replace": "new words"}, "exactly the keys"),
    ],
)
def test_transform_declarations_outside_the_schema_are_refused(change, message):
    with pytest.raises(RestateRefused, match=message):
        parse_transforms(_transforms(dict(TRANSFORM, **change)))


def test_a_repeated_transform_name_and_a_wrong_schema_are_refused():
    with pytest.raises(RestateRefused, match="invalid or repeated"):
        parse_transforms(_transforms(TRANSFORM, TRANSFORM))
    with pytest.raises(RestateRefused, match="transforms file must be"):
        parse_transforms(
            json.dumps({"schema": "other", "transforms": [TRANSFORM]}).encode()
        )


def test_an_outcome_that_does_not_hash_to_its_fingerprint_refuses_the_run():
    old = _fp([OLD_A])
    record = _record("us/statutes/a.yaml", old, [OLD_A + HINT])
    record["outcome"]["validate"]["validators"]["ci"]["issues"] = [OLD_A + HINT, OTHER]

    with pytest.raises(RestateRefused, match="does not hash to the reported"):
        _run(_ledger(_entry("us/statutes/a.yaml", old)), [record])


def test_reports_measured_against_another_ledger_refuse_the_run():
    old = _fp([OLD_A])
    record = _record("us/statutes/a.yaml", _fp([OLD_B]), [OLD_A + HINT])

    with pytest.raises(RestateRefused, match="not measured against this ledger"):
        _run(_ledger(_entry("us/statutes/a.yaml", old)), [record])


def test_an_active_record_without_an_audit_result_refuses_the_run():
    old = _fp([OLD_A])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old), _entry("us/statutes/b.yaml", old)
    )

    with pytest.raises(RestateRefused, match="have no audit result"):
        _run(ledger, [_record("us/statutes/a.yaml", old, [OLD_A])])
    with pytest.raises(RestateRefused, match="name no active ledger record"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [
                _record("us/statutes/a.yaml", old, [OLD_A]),
                _record("us/statutes/b.yaml", old, [OLD_A]),
            ],
        )


def test_a_passing_active_only_record_is_retired_and_one_with_pending_is_left():
    old = _fp([OLD_A])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old),
        _entry("us/statutes/gone.yaml", old),
        _entry("us/statutes/held.yaml", old, pending=_fp([OLD_B])),
        _entry("us/statutes/drift-held.yaml", old, pending=_fp([OLD_B])),
    )
    plan, out = _run(
        ledger,
        [
            _record("us/statutes/a.yaml", old, [OLD_A]),
            _record("us/statutes/gone.yaml", old, []),
            _record("us/statutes/held.yaml", old, []),
            _record("us/statutes/drift-held.yaml", old, [OLD_A + HINT]),
        ],
    )

    assert plan.retired == ("us/statutes/gone.yaml",)
    assert [path for path, _ in plan.left] == [
        "us/statutes/drift-held.yaml",
        "us/statutes/held.yaml",
    ]
    assert out == ledger.replace(_entry("us/statutes/gone.yaml", old).encode(), b"")
    head = load_validation_waivers_bytes(out, allow_expired=True, require_paths=False)
    assert sorted(head.entries) == [
        "us/statutes/a.yaml",
        "us/statutes/drift-held.yaml",
        "us/statutes/held.yaml",
    ]


def _report(tmp_path: Path, name: str, records: list[dict], **fields) -> Path:
    file = tmp_path / name
    file.parent.mkdir(parents=True, exist_ok=True)
    report = {"results": records, "scope": "full", "root": "/r", "waivers": "w.yaml"}
    report.update(fields)
    file.write_text(json.dumps(report))
    return file


def _part(index: int, count: int = 2, total: int = 2) -> dict:
    return {"key": f"k{index}", "index": index, "count": count, "total_paths": total}


def test_reports_must_be_of_one_audit_run(tmp_path):
    old = _fp([OLD_A])
    a = _record("us/statutes/a.yaml", old, [OLD_A])
    b = _record("us/statutes/b.yaml", old, [OLD_A])
    good = [
        _report(tmp_path, "g/0.json", [a], partition=_part(0)),
        _report(tmp_path, "g/1.json", [b], partition=_part(1)),
    ]
    assert sorted(load_audit_records(good)) == [
        "us/statutes/a.yaml",
        "us/statutes/b.yaml",
    ]

    cases = {
        "not of one audit run": [
            good[0],
            _report(tmp_path, "m/1.json", [b], partition=_part(1, count=3, total=9)),
        ],
        "cover 1 of 2 audit partitions": [good[0]],
        "is also in": [good[0], _report(tmp_path, "d/0.json", [b], partition=_part(0))],
        "two reports hold this module": [
            good[0],
            _report(tmp_path, "t/1.json", [a], partition=_part(1)),
        ],
        "more than one unpartitioned": [
            _report(tmp_path, "u/0.json", [a]),
            _report(tmp_path, "u/1.json", [b]),
        ],
        "partition record is malformed": [
            _report(tmp_path, "x/0.json", [a], partition={"index": 5, "count": 2})
        ],
        "--scope full": [_report(tmp_path, "i/0.json", [a], scope="incremental")],
        "could not verify": [
            _report(tmp_path, "v/0.json", [dict(a, unverified_discrepancy=True)])
        ],
    }
    for message, files in cases.items():
        with pytest.raises(RestateRefused, match=message):
            load_audit_records(files)
    other_root = _report(tmp_path, "r/1.json", [b], partition=_part(1), root="/other")
    with pytest.raises(RestateRefused, match="not of one audit run"):
        load_audit_records([good[0], other_root])


def test_run_identity_files_must_agree(tmp_path):
    old = _fp([OLD_A])
    files = []
    for index, path in enumerate(("us/statutes/a.yaml", "us/statutes/b.yaml")):
        files.append(
            _report(
                tmp_path,
                f"leg-{index}/audit.json",
                [_record(path, old, [OLD_A])],
                partition=_part(index),
            )
        )
        (tmp_path / f"leg-{index}/run-identity.json").write_text(
            json.dumps({"repository": "o/r", "run_id": "7", "head_sha": "a" * 40})
        )
    assert len(load_audit_records(files)) == 2
    (tmp_path / "leg-1/run-identity.json").write_text(
        json.dumps({"repository": "o/r", "run_id": "8", "head_sha": "a" * 40})
    )
    with pytest.raises(RestateRefused, match="not of one audit run"):
        load_audit_records(files)
    (tmp_path / "leg-1/run-identity.json").write_text("{}")
    with pytest.raises(RestateRefused, match="is not a run identity"):
        load_audit_records(files)


def test_a_passed_flag_that_contradicts_the_outcome_refuses_the_run():
    old = _fp([OLD_A])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old), _entry("us/statutes/b.yaml", old)
    )
    tampered = dict(_record("us/statutes/b.yaml", old, [OLD_A]), passed=True)

    with pytest.raises(RestateRefused, match="passed flag contradicts"):
        _run(ledger, [_record("us/statutes/a.yaml", old, [OLD_A]), tampered])


def test_an_outcome_out_of_canonical_order_refuses_the_run():
    old = _fp([OLD_A, OLD_B])
    record = _record("us/statutes/a.yaml", old, [OLD_A + HINT, OLD_B])
    issues = record["outcome"]["validate"]["validators"]["ci"]["issues"]
    issues.reverse()
    record["fingerprint"] = fingerprint_canonical_outcome(record["outcome"])

    with pytest.raises(RestateRefused, match="not in canonical order"):
        _run(_ledger(_entry("us/statutes/a.yaml", old)), [record])


def test_a_transform_is_judged_on_the_measured_message_not_on_a_reduced_one():
    measured = "Wrapper: Target: bad!"
    first = {
        "name": "one",
        "reference": "r",
        "applies_to": "^Wrapper: ",
        "delete": "^Wrapper: ",
    }
    second = {
        "name": "two",
        "reference": "r",
        "applies_to": "^Target: ",
        "delete": "!$",
    }
    old = _fp(["Target: bad"])

    with pytest.raises(RestateRefused, match="transforms one, two match one message"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, [measured])],
            _transforms(first, second),
        )


def test_a_deletion_that_is_not_at_the_end_of_the_message_refuses_the_run():
    inside = dict(TRANSFORM, delete="(?<=atom )1")
    old = _fp([OLD_A])
    measured = OLD_A.replace("atom 0", "atom 10")

    with pytest.raises(RestateRefused, match="at the end of the message"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, [measured])],
            _transforms(inside),
        )


def test_retiring_every_entry_is_refused():
    old = _fp([OLD_A])
    with pytest.raises(RestateRefused, match="every entry of the ledger"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, [])],
        )


def _cli(
    monkeypatch, tmp_path: Path, ledger: bytes, records: list[dict], transforms: bytes
):
    reports = tmp_path / "reports"
    reports.mkdir()
    for index, record in enumerate(records):
        _report(
            reports,
            f"leg-{index}/audit.json",
            [record],
            partition=_part(index, len(records), len(records)),
        )
        (reports / f"leg-{index}/run-identity.json").write_text(
            json.dumps({"repository": "o/r", "run_id": "7", "head_sha": "a" * 40})
        )
    (tmp_path / "ledger.yaml").write_bytes(ledger)
    (tmp_path / "transforms.json").write_bytes(transforms)
    monkeypatch.setattr(
        "sys.argv",
        [
            "axiom-encode",
            "validation-waivers",
            "restate",
            "--audit-json",
            str(reports),
            "--ledger",
            str(tmp_path / "ledger.yaml"),
            "--transforms",
            str(tmp_path / "transforms.json"),
            "--out-ledger",
            str(tmp_path / "out.yaml"),
            "--summary",
            str(tmp_path / "summary.md"),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        cli.main()
    return raised.value.code


def test_cli_writes_the_restated_ledger_the_summary_and_the_waiver_set_sha(
    monkeypatch, tmp_path, capsys
):
    old_a, old_b = _fp([OLD_A]), _fp([OLD_B])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old_a), _entry("us/statutes/b.yaml", old_b)
    )
    records = [
        _record("us/statutes/a.yaml", old_a, [OLD_A + HINT]),
        _record("us/statutes/b.yaml", old_b, [OLD_B + HINT, OTHER]),
    ]

    code = _cli(monkeypatch, tmp_path, ledger, records, _transforms())

    assert code == EXIT_LEFT_FOR_APPROVAL
    out = (tmp_path / "out.yaml").read_bytes()
    report = json.loads(capsys.readouterr().out)
    assert report["validation_waiver_set_sha256"] == hashlib.sha256(out).hexdigest()
    assert report["restated"] == 1 and report["left_for_single_approval"] == [
        "us/statutes/b.yaml"
    ]
    assert out == ledger.replace(old_a.encode(), records[0]["fingerprint"].encode())
    summary = (tmp_path / "summary.md").read_text()
    assert report["validation_waiver_set_sha256"] in summary
    assert "us/statutes/b.yaml" in summary and str(tmp_path) not in summary
    assert (tmp_path / "ledger.yaml").read_bytes() == ledger


def test_cli_exits_zero_when_every_drift_is_proven(monkeypatch, tmp_path, capsys):
    old = _fp([OLD_A])
    code = _cli(
        monkeypatch,
        tmp_path,
        _ledger(_entry("us/statutes/a.yaml", old)),
        [_record("us/statutes/a.yaml", old, [OLD_A + HINT])],
        _transforms(),
    )
    assert code == EXIT_PROVEN


def test_cli_refusal_writes_nothing(monkeypatch, tmp_path, capsys):
    old = _fp([OLD_A])
    wide = dict(TRANSFORM, applies_to="^Source scope mismatch")
    code = _cli(
        monkeypatch,
        tmp_path,
        _ledger(_entry("us/statutes/a.yaml", old)),
        [_record("us/statutes/a.yaml", old, [OLD_A + HINT])],
        _transforms(wide),
    )

    assert code == EXIT_REFUSED
    assert "refused" in capsys.readouterr().err
    assert (
        not (tmp_path / "out.yaml").exists() and not (tmp_path / "summary.md").exists()
    )


def test_cli_refuses_an_output_path_that_is_an_audit_report(
    monkeypatch, tmp_path, capsys
):
    old = _fp([OLD_A])
    report = _report(
        tmp_path, "report.json", [_record("us/statutes/a.yaml", old, [OLD_A])]
    )
    (tmp_path / "ledger.yaml").write_bytes(_ledger(_entry("us/statutes/a.yaml", old)))
    (tmp_path / "transforms.json").write_bytes(_transforms())
    before = report.read_bytes()
    monkeypatch.setattr(
        "sys.argv",
        [
            "axiom-encode",
            "validation-waivers",
            "restate",
            "--audit-json",
            str(report),
            "--ledger",
            str(tmp_path / "ledger.yaml"),
            "--transforms",
            str(tmp_path / "transforms.json"),
            "--out-ledger",
            str(report),
            "--summary",
            str(tmp_path / "summary.md"),
        ],
    )
    with pytest.raises(SystemExit) as raised:
        cli.main()

    assert raised.value.code == EXIT_REFUSED and report.read_bytes() == before
    assert "also an input" in capsys.readouterr().err


def test_partition_reports_must_agree_on_keys_totals_and_cost_table(tmp_path):
    old = _fp([OLD_A])
    a = _record("us/statutes/a.yaml", old, [OLD_A])
    b = _record("us/statutes/b.yaml", old, [OLD_A])
    same_key = [
        _report(tmp_path, "k/0.json", [a], partition=dict(_part(0), key="same")),
        _report(tmp_path, "k/1.json", [b], partition=dict(_part(1), key="same")),
    ]
    with pytest.raises(RestateRefused, match="its own partition key"):
        load_audit_records(same_key)
    wrong_total = [
        _report(tmp_path, "t/0.json", [a], partition=_part(0, total=999)),
        _report(tmp_path, "t/1.json", [b], partition=_part(1, total=999)),
    ]
    with pytest.raises(RestateRefused, match="hold 2 results"):
        load_audit_records(wrong_total)
    cost = [
        _report(
            tmp_path, "c/0.json", [a], partition=dict(_part(0), cost_table_sha256="1")
        ),
        _report(
            tmp_path, "c/1.json", [b], partition=dict(_part(1), cost_table_sha256="2")
        ),
    ]
    with pytest.raises(RestateRefused, match="not of one audit run"):
        load_audit_records(cost)


def test_an_incomplete_outcome_cannot_retire_an_entry():
    old = _fp([OLD_A])
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old), _entry("us/statutes/b.yaml", old)
    )
    bare = {
        "schema": "rulespec-validation-failure/v1",
        "validate": {"passed": True, "validators": {}},
        "companion": {"passed": True, "failures": []},
    }
    forged = {
        "path": "us/statutes/b.yaml",
        "kind": "active",
        "passed": True,
        "fingerprint": fingerprint_canonical_outcome(bare),
        "outcome": bare,
        "expected_fingerprint": old,
    }
    with pytest.raises(RestateRefused, match="is not rulespec-validation-failure/v1"):
        _run(ledger, [_record("us/statutes/a.yaml", old, [OLD_A]), forged])


def test_a_transform_that_matches_the_companion_path_refuses_the_run():
    declared = {
        "name": "yaml-suffix",
        "reference": "r",
        "applies_to": "^Bad input ",
        "delete": "\\.yaml$",
    }
    old = _fp(["Bad input x"])
    with pytest.raises(RestateRefused, match="companion-test text"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, ["Bad input x.yaml"])],
            _transforms(declared),
        )


def test_a_match_that_deletes_no_character_refuses_the_run():
    empty = dict(TRANSFORM, delete="(?<=`src/a`\\.)$")
    old = _fp([OLD_A])
    with pytest.raises(RestateRefused, match="at the end of the message"):
        _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, [OLD_A])],
            _transforms(empty),
        )


def test_retiring_an_entry_keeps_the_comment_and_blank_line_after_it():
    old = _fp([OLD_A])
    note = "\n    # b keeps its separate approval\n\n"
    ledger = _ledger(
        _entry("us/statutes/a.yaml", old), note, _entry("us/statutes/b.yaml", old)
    )
    plan, out = _run(
        ledger,
        [
            _record("us/statutes/a.yaml", old, []),
            _record("us/statutes/b.yaml", old, [OLD_A]),
        ],
    )
    assert plan.retired == ("us/statutes/a.yaml",)
    assert out == ledger.replace(_entry("us/statutes/a.yaml", old).encode(), b"")
    assert note.encode() in out


def test_a_ledger_key_with_a_yaml_escape_is_found():
    old = _fp([OLD_A])
    escaped = _entry("us/statutes/a.yaml", old).replace('"us/', '"\\x75s/')
    ledger = _ledger(escaped)
    record = _record("us/statutes/a.yaml", old, [OLD_A + HINT])
    plan, out = _run(ledger, [record])
    assert [item.path for item in plan.restated] == ["us/statutes/a.yaml"]
    assert out == ledger.replace(old.encode(), record["fingerprint"].encode())


def test_the_proof_has_the_resolution_of_the_approved_fingerprint():
    """Documented limit: what the old text did not tell apart stays equal."""
    old = _fp([OLD_A])
    adult = OLD_A + HINT.replace("`src/a`", "`src/adult`")
    child = OLD_A + HINT.replace("`src/a`", "`src/child`")
    for measured in (adult, child):
        plan, _ = _run(
            _ledger(_entry("us/statutes/a.yaml", old)),
            [_record("us/statutes/a.yaml", old, [measured])],
        )
        assert len(plan.restated) == 1


def test_cli_refuses_an_output_that_is_a_run_identity_or_a_hard_link_to_the_ledger(
    monkeypatch, tmp_path, capsys
):
    old = _fp([OLD_A])
    report = _report(
        tmp_path, "leg/audit.json", [_record("us/statutes/a.yaml", old, [OLD_A])]
    )
    identity = tmp_path / "leg/run-identity.json"
    identity.write_text(
        json.dumps({"repository": "o/r", "run_id": "7", "head_sha": "a" * 40})
    )
    ledger = tmp_path / "ledger.yaml"
    ledger.write_bytes(_ledger(_entry("us/statutes/a.yaml", old)))
    (tmp_path / "transforms.json").write_bytes(_transforms())
    link = tmp_path / "link.yaml"
    link.hardlink_to(ledger)
    for out_ledger, summary in (
        (link, tmp_path / "s.md"),
        (tmp_path / "o.yaml", identity),
    ):
        monkeypatch.setattr(
            "sys.argv",
            [
                "axiom-encode",
                "validation-waivers",
                "restate",
                "--audit-json",
                str(report.parent),
                "--ledger",
                str(ledger),
                "--transforms",
                str(tmp_path / "transforms.json"),
                "--out-ledger",
                str(out_ledger),
                "--summary",
                str(summary),
            ],
        )
        with pytest.raises(SystemExit) as raised:
            cli.main()
        assert raised.value.code == EXIT_REFUSED
        assert "also an input" in capsys.readouterr().err
    assert json.loads(identity.read_text())["run_id"] == "7"
    assert ledger.read_bytes() == _ledger(_entry("us/statutes/a.yaml", old))
