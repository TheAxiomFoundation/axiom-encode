"""State SNAP utility allowance places in the two federal files."""

from types import SimpleNamespace

import pytest

from axiom_encode.cli import (
    _issue_mentions_delegated_policy_setting,
    _try_repair_generated_delegated_policy_settings_for_apply,
)
from axiom_encode.harness.validator_pipeline import (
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
