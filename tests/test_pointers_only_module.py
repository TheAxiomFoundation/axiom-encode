"""A module that only points to other rules does not land (#3182)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.harness.non_computational import (
    CHECK_NON_COMPUTATIONAL_ADMISSION,
    CHECK_ZERO_RULE_POINTERS_ONLY_ADMISSION,
    holds_only_pointers,
    non_computational_admission_refusal,
    zero_rule_admission_refusal,
    zero_rule_block,
)
from tests.test_encode_review_finding_apply import (
    BASE_CASES,
    BASE_RULESPEC,
    RELATIVE_OUTPUT,
    run_encode_apply,
)
from tests.test_non_computational_outcome import (
    DEFERRAL,
    MANUAL,
    WITH_RULE,
    _committed_unit,
)

__all__ = ["run_encode_apply"]

TARGET = "us:policies/example-agency/2030-amounts#standard_amount"
PREFIX = f"[{CHECK_ZERO_RULE_POINTERS_ONLY_ADMISSION.id}] "


def _pointer(kind: str = "restates", **more) -> dict:
    relation = {"type": kind, "target": TARGET}
    return {
        "name": f"{kind}_standard_amount",
        "kind": "source_relation",
        "source_relation": relation,
        **more,
    }


VERIFIED = _pointer(verification={"values": {"standard_amount": 217}})
SETS = _pointer("sets")
PARAMETER = {
    "name": "state_amount",
    "kind": "parameter",
    "dtype": "Money",
    "versions": [{"effective_from": "2030-10-01", "formula": "485"}],
}
RELATION = {"name": "member_of_unit", "kind": "data_relation"}


def _module(rules, **module) -> str:
    payload = {"format": "rulespec/v1", "module": module or {"summary": "x"}}
    return yaml.safe_dump({**payload, "rules": rules}, sort_keys=False)


POINTERS_ONLY = _module([_pointer()])


@pytest.mark.parametrize(
    "rules",
    [
        [_pointer()],
        [VERIFIED],
        [VERIFIED, _pointer()],
        # The other records that name a rule and compute nothing.
        [_pointer("implements")],
        [_pointer("cites"), _pointer("amends"), _pointer("defines")],
        [_pointer(), _pointer("delegates")],
        # Another spelling of the same record.
        [_pointer(" Restates ")],
        [{**_pointer(), "kind": "Source_Relation"}],
    ],
)
def test_only_pointers_are_refused(rules):
    refusal = zero_rule_admission_refusal(_module(rules))
    assert refusal is not None and refusal.startswith(PREFIX)
    assert zero_rule_admission_refusal(_module(rules).encode()) == refusal
    assert zero_rule_block(refusal) == "pointers_only"


def test_the_refusal_names_the_rules_and_the_next_step():
    refusal = zero_rule_admission_refusal(POINTERS_ONLY)
    assert f'("{TARGET}")' in refusal
    assert "request the whole one" in refusal and "needs no module" in refusal
    assert "has to be quoted at its place" in refusal
    assert "also beside rules of its own" in refusal
    refusal = zero_rule_admission_refusal(_module([_pointer()] * 5))
    assert refusal.count(TARGET) == 3 and " and 2 more)" in refusal
    # A record without a target has its own finding elsewhere.
    bare = {**_pointer(), "source_relation": {"type": "restates"}}
    assert "another rule, so" in zero_rule_admission_refusal(_module([bare]))


def test_the_refusal_prints_a_target_escaped_and_cut():
    record = _pointer()
    record["source_relation"]["target"] = "us:a/b#c\nstatus=passed\n" + "x" * 5000
    refusal = zero_rule_admission_refusal(_module([record]))
    assert "\n" not in refusal and len(refusal) < 1500
    assert '"us:a/b#c\\nstatus=passed\\nxxx' in refusal
    assert 'xxx...")' in refusal


def test_a_deferral_beside_the_pointers_is_no_rule_either():
    deferred = [{"output": "y", "reason": "Needs section 7873."}]
    refusal = zero_rule_admission_refusal(
        _module([_pointer()], deferred_outputs=deferred)
    )
    assert refusal is not None and refusal.startswith(PREFIX)


@pytest.mark.parametrize(
    "rules",
    [
        [PARAMETER],
        [_pointer(), PARAMETER],
        [PARAMETER, VERIFIED, _pointer("delegates")],
        [_pointer(), RELATION],
        # The engine acts on `sets`: it fills the slot of another rule.
        [SETS],
        [_pointer(), SETS],
        [_pointer(" Sets ")],
        # The kind decides, not the field.
        [{**_pointer(), "kind": "derived"}],
        # Malformed entries are left to the checks that read the module.
        [{**_pointer(), "source_relation": "restates"}],
        [_pointer(), "restates"],
    ],
)
def test_a_rule_beside_the_pointers_is_admitted(rules):
    assert not holds_only_pointers({"rules": rules})
    assert zero_rule_admission_refusal(_module(rules)) is None


def test_the_other_refusals_keep_their_reason():
    for rules in (None, [], [_pointer("delegates")]):
        content = _module(rules)
        refusal = zero_rule_admission_refusal(content)
        assert refusal == non_computational_admission_refusal(content)
        assert refusal.startswith(f"[{CHECK_NON_COMPUTATIONAL_ADMISSION.id}] ")
        assert zero_rule_block(refusal) == "non_computational"
    refusal = zero_rule_admission_refusal(DEFERRAL)
    assert zero_rule_block(refusal) == "deferred_only"


def test_text_that_is_no_rulespec_is_left_to_the_other_checks():
    body = POINTERS_ONLY.split("\n", 1)[1]
    assert zero_rule_admission_refusal(body) is None
    assert zero_rule_admission_refusal("format: rulespec/v2\n" + body) is None
    for rules in (None, [], {}, "restates"):
        assert not holds_only_pointers({"rules": rules})


# -- the landing entry points --------------------------------------------------


@pytest.mark.parametrize("baseline", [None, WITH_RULE, POINTERS_ONLY])
def test_promotion_refuses_it_new_or_as_a_replacement(tmp_path: Path, baseline):
    relative = Path("us/manual/ssa/poms/si/00502.120/block-5.yaml")
    kwargs = {}
    if baseline is not None:
        module = tmp_path / "base" / relative
        module.parent.mkdir(parents=True)
        module.write_text(baseline)
        kwargs = {"replacement_baseline_root": tmp_path / "base"}
    with pytest.raises(ValueError, match=r"zero-rule-module/pointers-only"):
        cli._validate_reviewed_candidate_unit(
            repo_path=tmp_path,
            citation=MANUAL,
            rulespec_relative=relative,
            companion_relative=relative.with_name("block-5.test.yaml"),
            before={relative: POINTERS_ONLY.encode()},
            local_corpus_release=None,
            axiom_rules_path=tmp_path,
            axiom_compose_path=None,
            dependency_roots=(),
            **kwargs,
        )


def test_the_review_record_refuses_it(tmp_path: Path):
    repo = _committed_unit(tmp_path, POINTERS_ONLY)
    with pytest.raises(ValueError, match=r"zero-rule-module/pointers-only"):
        cli._review_record_unit_bytes(repo, MANUAL)


def test_apply_reads_the_candidate_bytes(tmp_path: Path):
    module = tmp_path / "m.yaml"
    module.write_text(POINTERS_ONLY)
    result = SimpleNamespace(success=True, error=None, output_file=str(module))
    refusal = cli._encode_apply_non_computational_refusal(result)
    assert refusal is not None and refusal.startswith(PREFIX)
    module.write_text(_module([_pointer(), PARAMETER]))
    assert cli._encode_apply_non_computational_refusal(result) is None


@pytest.mark.parametrize(
    ("replaced", "finding"), [(False, False), (True, False), (True, True)]
)
def test_a_module_that_a_repair_reduced_to_pointers_is_not_applied(
    run_encode_apply, capsys, replaced, finding
):
    """The repair works in the overlay: the candidate file still has its rules."""

    def validate(result, **_kwargs):
        assert not holds_only_pointers(
            yaml.safe_load(Path(result.output_file).read_text())
        )
        return True, [], {RELATIVE_OUTPUT: POINTERS_ONLY}

    attempt = run_encode_apply(
        BASE_RULESPEC,
        BASE_CASES,
        replaced_rulespec=BASE_RULESPEC if replaced else None,
        replaced_tests=BASE_CASES if replaced else None,
        finding=finding,
        validate=validate,
    )

    assert attempt.exit_code == 1
    outcome = attempt.run.outcome
    assert outcome["status"] == "apply_blocked_pointers_only"
    assert outcome["final_success"] is False
    assert outcome["apply_error"].startswith(PREFIX)
    assert TARGET in outcome["apply_error"]
    printed = f"apply=blocked_pointers_only:{outcome['apply_error']}"
    assert printed in capsys.readouterr().out
    attempt.apply.assert_not_called()
    if replaced:
        assert attempt.target.read_text() == BASE_RULESPEC
    # The module with the review finding stays, and so does the finding.
    assert ("open_finding" in outcome) is finding
    if finding:
        record = outcome["open_finding"]
        assert record["kind"] == cli.ZERO_RULE_REPLACEMENT_OPEN_FINDING
        assert record["module"] == RELATIVE_OUTPUT.as_posix()
        assert record["refusal"] == outcome["apply_error"]
