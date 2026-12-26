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
from tests.test_non_computational_outcome import (
    DEFERRAL,
    MANUAL,
    WITH_RULE,
    _committed_unit,
)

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
