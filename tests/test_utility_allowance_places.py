"""State SNAP utility allowance places in the two federal files."""

import subprocess
from types import SimpleNamespace

import pytest

from axiom_encode.cli import (
    _issue_mentions_delegated_policy_setting,
    _try_repair_generated_delegated_policy_settings_for_apply,
)
from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
    _authoritative_rulespec_dependency_scope,
    find_delegated_policy_setting_issues,
)

OLD = "us:regulations/7-cfr/273/9"
NEW = OLD + "/d/6/iii/F"
SHARED = OLD + "#snap_state_standard_utility_allowance_delegation"
KINDS = ("standard", "limited", "individual")
HEADER = "format: rulespec/v1\nrules:\n"
LOCAL = "".join(
    f"- name: snap_{kind}_utility_allowance\n  kind: derived\n  dtype: Money\n"
    for kind in KINDS
)


def place(base, kind):
    return f"{base}#snap_{kind}_utility_allowance_state_option"


def record(base, kind, delegation=None, target=None, prefix=""):
    target = target or place(base, kind)
    delegation = delegation or (SHARED if base == OLD else target + "_delegation")
    return f"""- name: {prefix}sets_snap_{kind}_utility_allowance
  kind: source_relation
  source_relation:
    type: sets
    target: {target}
    authority: state
    value: us-zz:policies/snap#snap_{kind}_utility_allowance
    basis:
      delegation: {delegation}
"""


def state(records="", *imports):
    tail = "imports:\n" + "".join(f"- {base}\n" for base in imports) if imports else ""
    return HEADER + records + LOCAL + tail


def all_records(base):
    return "".join(record(base, kind) for kind in KINDS)


def missing(base, kind):
    return (
        "Delegated policy setting missing source_relation: "
        f"`snap_{kind}_utility_allowance` encodes a state-set SNAP {kind} utility allowance. "
        "The canonical encoding is a non-executable `kind: source_relation` "
        "record with `source_relation.type: sets`, "
        f"`source_relation.target: {place(base, kind)}`, "
        "`source_relation.value` pointing to the local setting, and "
        "`source_relation.basis.delegation` pointing to the upstream "
        "delegation authority. Executable formulas should consume the "
        "federal delegated hook rather than a state-specific local output."
    )


def wrong(kind, target, base):
    return (
        "Delegated policy setting wrong source_relation target: "
        f"`sets_snap_{kind}_utility_allowance` points a state-set SNAP {kind} utility allowance "
        f"to `{target}`. The canonical target is "
        f"`{place(base, kind)}`; `source_relation.value` should "
        "point to the local setting and `source_relation.basis.delegation` "
        "should point to the upstream delegation authority."
    )


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "rulespec-us"
    policy = root / "us-zz"
    file = policy / "policies/snap.yaml"
    file.parent.mkdir(parents=True)
    result = SimpleNamespace(output_file=file, runner="us-zz")

    def run(bases, before, issues, after=None, *, trigger=None, executable=KINDS):
        for base in bases:
            federal = root / (base.replace(":", "/") + ".yaml")
            federal.parent.mkdir(parents=True, exist_ok=True)
            federal.write_text(
                HEADER
                + "".join(
                    f"- name: {place(base, kind).split('#')[1]}\n"
                    f"  kind: {'derived' if base == OLD or kind in executable else 'source_relation'}\n"
                    for kind in KINDS
                )
            )
        file.write_text(before)

        def findings():
            kwargs = {"policy_repo_path": policy} if bases else {}
            return find_delegated_policy_setting_issues(
                file.read_text(), rules_file=file, **kwargs
            )

        with _authoritative_rulespec_dependency_scope((root,)):
            found = findings()
            assert found == issues
            for issue in found:
                if issue.startswith("[rulespec:source-relation]"):
                    assert (
                        issue.check
                        == "rulespec:source-relation/delegated-setting-place"
                    )
            _try_repair_generated_delegated_policy_settings_for_apply(
                result,
                output_root=root,
                policy_repo_path=policy if bases else None,
                issues=trigger or found,
            )
            assert file.read_text() == (after or before)
            assert findings() == ([] if after else issues)

    return run


@pytest.mark.parametrize(
    "bases,base", [((OLD,), OLD), ((OLD, NEW), NEW), ((OLD, NEW), OLD)]
)
def test_one_place_per_kind(checkout, bases, base):
    checkout(bases, state(all_records(base), base), [])


@pytest.mark.parametrize("bases,base", [((OLD,), OLD), ((OLD, NEW), NEW)])
def test_missing_places(checkout, bases, base):
    checkout(
        bases,
        state(),
        [missing(base, kind) for kind in KINDS],
        state(all_records(base), base),
    )


def test_older_file_retargets_paragraph_records(checkout):
    checkout(
        (OLD,),
        state(all_records(NEW), NEW),
        [wrong(kind, place(NEW, kind), OLD) for kind in KINDS],
        state(all_records(OLD), NEW, OLD),
    )


def test_without_policy_path(checkout):
    checkout((), state(), [missing(OLD, kind) for kind in KINDS])


@pytest.mark.parametrize(
    "base,given",
    [
        (NEW, SHARED),
        (OLD, place(NEW, "standard") + "_delegation"),
        (NEW, place(NEW, "limited") + "_delegation"),
    ],
)
def test_delegation_belongs_to_place(checkout, base, given):
    target = place(base, "standard")
    right = SHARED if base == OLD else target + "_delegation"
    rest = record(base, "limited") + record(base, "individual")
    issue = (
        "[rulespec:source-relation] Delegated policy setting wrong delegation record: "
        f"`sets_snap_standard_utility_allowance` sets `{target}`. The delegation record of this place is "
        f"`{right}`; the State file names `{given}`."
    )
    checkout(
        (OLD, NEW),
        state(record(base, "standard", given) + rest, base),
        [issue],
        state(all_records(base), base),
    )


def test_two_places_stay_for_author(checkout):
    issue = (
        "[rulespec:source-relation] Delegated policy setting sets two places: "
        f"the SNAP standard utility allowance is set at `{place(NEW, 'standard')}` "
        f"and at `{place(OLD, 'standard')}`. Set one of them."
    )
    assert not _issue_mentions_delegated_policy_setting(issue)
    checkout(
        (OLD, NEW),
        state(all_records(OLD) + record(NEW, "standard", prefix="also_"), OLD, NEW),
        [issue],
    )


def test_shelter_target_moves_to_paragraph(checkout):
    target = OLD + "#snap_utility_allowance_for_shelter_costs"
    rest = record(NEW, "limited") + record(NEW, "individual")
    checkout(
        (OLD, NEW),
        state(record(OLD, "standard", target=target) + rest, OLD),
        [wrong("standard", target, NEW)],
        state(all_records(NEW), OLD, NEW),
    )


def test_kinds_can_use_different_files(checkout):
    records = (
        record(NEW, "standard") + record(NEW, "limited") + record(OLD, "individual")
    )
    checkout((OLD, NEW), state(records, NEW, OLD), [])


def test_only_paragraph_remains(checkout):
    checkout(
        (NEW,),
        state(all_records(OLD), OLD),
        [],
        state(all_records(NEW), OLD, NEW),
        trigger=[f"RuleSpec source relation sets target {place(OLD, 'standard')}"],
    )


def test_only_executable_paragraph_places_count(checkout):
    records = (
        record(NEW, "standard") + record(OLD, "limited") + record(OLD, "individual")
    )
    checkout(
        (OLD, NEW),
        state(),
        [missing(NEW, "standard"), missing(OLD, "limited"), missing(OLD, "individual")],
        state(records, NEW, OLD),
        executable=("standard",),
    )


def test_missing_delegation_is_checked_by_source_relation(checkout):
    before = state(all_records(NEW), NEW).replace(
        f"    basis:\n      delegation: {place(NEW, 'standard')}_delegation\n", ""
    )
    checkout((OLD, NEW), before, [])


def test_missing_kind_keeps_other_places(checkout):
    present = record(OLD, "standard") + record(NEW, "individual")
    checkout(
        (OLD, NEW),
        state(present, OLD, NEW),
        [missing(NEW, "limited")],
        state(present + record(NEW, "limited"), OLD, NEW),
    )


SHELTER = OLD + "#snap_utility_allowance_for_shelter_costs"
PARAGRAPH_DELEGATION = place(NEW, "standard") + "_delegation"
OTHER_KINDS = record(OLD, "limited") + record(OLD, "individual")


def unresolved(target):
    return (
        "Validation failed: RuleSpec source relation `sets_snap_standard_utility_allowance` "
        f"sets target `{target}`, but the target does not resolve to an executable "
        "parameter or derived rule in the merged program"
    )


@pytest.mark.parametrize(
    "bases,stray_first", [((OLD,), False), ((OLD, NEW), False), ((OLD, NEW), True)]
)
def test_stray_keeps_existing_standard_place(checkout, bases, stray_first):
    existing = record(OLD, "standard", prefix="existing_")

    def records(standard):
        pair = standard + existing if stray_first else existing + standard
        return state(pair + OTHER_KINDS, OLD)

    checkout(
        bases,
        records(record(OLD, "standard", target=SHELTER)),
        [],
        records(record(OLD, "standard")),
        trigger=[unresolved(SHELTER)],
    )


def test_other_kinds_do_not_keep_standard_at_older_place(checkout):
    checkout(
        (OLD, NEW),
        state(record(OLD, "standard", target=SHELTER) + OTHER_KINDS, OLD),
        [wrong("standard", SHELTER, NEW)],
        state(record(NEW, "standard") + OTHER_KINDS, OLD, NEW),
        trigger=[unresolved(SHELTER)],
    )


def test_dropped_standard_record_leaves_paragraph_place(checkout):
    rest = record(NEW, "limited") + record(NEW, "individual")
    checkout(
        (NEW,),
        state(
            record(OLD, "standard", prefix="existing_")
            + record(OLD, "standard", target=SHELTER)
            + rest,
            OLD,
            NEW,
        ),
        [],
        state(all_records(NEW), OLD, NEW),
        trigger=[unresolved(SHELTER)],
    )


@pytest.mark.parametrize("base", [OLD, NEW])
def test_engine_refusal_adds_only_missing_import(checkout, base):
    before = state(all_records(base))
    checkout(
        (OLD, NEW),
        before,
        [],
        before + f"\nimports:\n  - {base}\n",
        trigger=[unresolved(place(base, "standard"))],
    )


@pytest.mark.parametrize("base", [OLD, NEW])
def test_engine_refusal_wraps_parameter_at_either_place(checkout, base):
    name = "snap_standard_utility_allowance"
    value = f"us-zz:policies/snap#{name}"
    wrapper = name + "_state_value"
    local = LOCAL.replace(
        "  kind: derived\n  dtype: Money\n",
        "  kind: parameter\n  dtype: Money\n  versions:\n"
        "  - effective_from: '2025-01-01'\n    formula: \"1\"\n",
        1,
    )
    derived = f"""- name: {wrapper}
  kind: derived
  versions:
  - effective_from: '2025-01-01'
    formula: {name}
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: import
        import:
          target: {value}
          output: {name}
          hash: sha256:local
  dtype: Money
"""
    before = state(all_records(base), base).replace(LOCAL, local)
    after = before.replace(value, value + "_state_value").replace(
        local, derived + local
    )
    checkout(
        (OLD, NEW),
        before,
        [],
        after,
        trigger=[
            "Validator: RuleSpec source relation `sets_snap_standard_utility_allowance` "
            f"cannot bind `{value}` (parameter) to `{place(base, 'standard')}` (derived)"
        ],
    )


def test_absent_paragraph_refusal_leaves_imports_alone(checkout):
    checkout(
        (OLD,),
        state(all_records(OLD)),
        [],
        trigger=[unresolved(place(NEW, "standard"))],
    )


def delegation_issue(target, right, given, prefix=""):
    return (
        "[rulespec:source-relation] Delegated policy setting wrong delegation record: "
        f"`{prefix}sets_snap_standard_utility_allowance` sets `{target}`. "
        f"The delegation record of this place is `{right}`; the State file names `{given}`."
    )


@pytest.mark.parametrize("bases", [(OLD,), (OLD, NEW)])
def test_validator_passes_state_policy_path(checkout, tmp_path, monkeypatch, bases):
    expected = (
        [delegation_issue(place(OLD, "standard"), SHARED, PARAGRAPH_DELEGATION)]
        if NEW in bases
        else []
    )
    checkout(
        bases,
        state(record(OLD, "standard", PARAGRAPH_DELEGATION) + OTHER_KINDS, OLD),
        expected,
        trigger=["unrelated"],
    )
    policy = tmp_path / "rulespec-us/us-zz"
    pipeline = ValidatorPipeline(
        policy_repo_path=policy,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        local_corpus_release=None,
    )

    def fake_compile(rules_file, output_path):
        return (
            subprocess.CompletedProcess(["axiom-rules-engine"], 0, "", ""),
            {"program": {"parameters": [], "derived": [], "relations": []}},
        )

    monkeypatch.setattr(pipeline, "_compile_rulespec_to_artifact", fake_compile)
    with _authoritative_rulespec_dependency_scope((policy.parent,)):
        result = pipeline._run_rulespec_ci(policy / "policies/snap.yaml")
    assert [
        issue for issue in result.issues if "wrong delegation record" in issue
    ] == expected


def test_older_file_preserves_delegation_when_adding_limited(checkout):
    present = record(OLD, "standard", PARAGRAPH_DELEGATION) + record(OLD, "individual")
    checkout(
        (OLD,),
        state(present, OLD),
        [missing(OLD, "limited")],
        state(present + record(OLD, "limited"), OLD),
    )


def test_yaml_suffix_is_preserved_when_fixing_delegation(checkout):
    target = place(NEW + ".yaml", "standard")
    before = state(
        record(NEW, "standard", SHARED, target=target) + OTHER_KINDS, NEW, OLD
    )
    checkout(
        (OLD, NEW),
        before,
        [delegation_issue(place(NEW, "standard"), PARAGRAPH_DELEGATION, SHARED)],
        before.replace(SHARED, PARAGRAPH_DELEGATION, 1),
    )


def test_second_record_at_same_place_gets_its_delegation(checkout):
    checkout(
        (OLD, NEW),
        state(all_records(NEW) + record(NEW, "standard", SHARED, prefix="also_"), NEW),
        [
            delegation_issue(
                place(NEW, "standard"), PARAGRAPH_DELEGATION, SHARED, "also_"
            )
        ],
        state(all_records(NEW) + record(NEW, "standard", prefix="also_"), NEW),
    )
