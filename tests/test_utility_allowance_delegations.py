"""Which record a State's page names when it sets a SNAP utility allowance."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.cli import (
    _source_relation_preservation_issues,
    _try_repair_generated_delegated_policy_settings_for_apply,
)
from axiom_encode.harness.validator_pipeline import (
    _authoritative_rulespec_dependency_scope,
)

FEDERAL = "us:regulations/7-cfr/273/9"
PAGE = "us-nc:policies/dhhs/allowances"
ALLOWANCES = {
    kind: f"snap_{kind}_utility_allowance_state_option"
    for kind in ("standard", "limited", "individual")
}
AMOUNTS = {
    "standard": "heating_cooling_standard_utility_allowance",
    "limited": "basic_utility_allowance",
    "individual": "telephone_utility_allowance",
}
OWN = {f"{place}_delegation": place for place in ALLOWANCES.values()}
#: The record that a federal file without the three has for all of them.
SHARED = "snap_state_standard_utility_allowance_delegation"
ALL_OF_THEM = {SHARED: "snap_utility_allowance_for_shelter_costs"}


def _amount(name: str, formula: str) -> dict:
    return {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "unit": "USD",
        "versions": [{"effective_from": "2026-10-01", "formula": formula}],
    }


def _record(name: str, **relation) -> dict:
    return {"name": name, "kind": "source_relation", "source_relation": relation}


def _sets(kind: str, delegation: str | None, place: str | None = None) -> dict:
    """The page's record for one allowance. Without a delegation it has no basis."""
    basis = {"basis": {"delegation": delegation}} if delegation else {}
    target, value = f"{FEDERAL}#{place or ALLOWANCES[kind]}", f"{PAGE}#{AMOUNTS[kind]}"
    return _record(f"sets_{kind}", type="sets", target=target, value=value, **basis)


class Rules:
    """A federal file, an older one for a paragraph of it, and a State's new page."""

    def __init__(self, folder: Path) -> None:
        self.root = folder / "rulespec-us"
        self.out = folder / "out"
        self.page = self.out / "runner/policies/dhhs/allowances.yaml"
        (self.root / "us-nc").mkdir(parents=True)

    def federal(self, records, name: str = "9", more: str = "") -> None:
        file = self.root / f"us/regulations/7-cfr/273/{name}.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        pairs = records.items() if isinstance(records, dict) else records
        rules = [
            _record(record, type="delegates", target=f"{FEDERAL}{more}#{place}")
            for record, place in pairs
        ]
        if name == "9":
            rules += [_amount(place, "0") for place in ALLOWANCES.values()]
        file.write_text(yaml.safe_dump({"format": "rulespec/v1", "rules": rules}))

    def repaired(self, *sets: dict) -> dict[str, str | None]:
        """What the page names for each place, after the repair."""
        rules = [_amount(name, str(n)) for n, name in enumerate(AMOUNTS.values())]
        page = {"format": "rulespec/v1", "imports": [FEDERAL], "rules": [*rules, *sets]}
        self.page.parent.mkdir(parents=True, exist_ok=True)
        self.page.write_text(yaml.safe_dump(page))
        self.before = self.page.read_text()
        with _authoritative_rulespec_dependency_scope((self.root,)):
            self.said = _try_repair_generated_delegated_policy_settings_for_apply(
                SimpleNamespace(output_file=self.page, runner="runner"),
                output_root=self.out,
                policy_repo_path=self.root / "us-nc",
                issues=["Delegated policy setting missing source_relation"],
            )
        return {
            body["target"].partition("#")[2]: body.get("basis", {}).get("delegation")
            for rule in yaml.safe_load(self.page.read_text())["rules"]
            if (body := rule.get("source_relation"))
        }


@pytest.fixture
def rules(tmp_path: Path) -> Rules:
    return Rules(tmp_path)


def _each(record: str) -> dict[str, str]:
    return {place: f"{FEDERAL}#{record.format(place)}" for place in ALLOWANCES.values()}


def test_a_new_record_names_the_delegation_of_its_allowance(rules: Rules) -> None:
    rules.federal(OWN)
    assert rules.repaired() == _each("{}_delegation")


def test_a_new_record_names_the_shared_delegation(rules: Rules) -> None:
    rules.federal(ALL_OF_THEM | {"self_employment_delegation": "self_employment_cost"})
    assert rules.repaired() == _each(SHARED)


@pytest.mark.parametrize(
    "records",
    [
        {},
        # The shared name, and it leaves one allowance to the State.
        {SHARED: ALLOWANCES["standard"]},
        # One of the three has a record of its own already.
        ALL_OF_THEM | {"own": ALLOWANCES["standard"]},
    ],
)
def test_nobody_invents_a_delegation(rules: Rules, records) -> None:
    rules.federal(records)
    found = rules.repaired()
    own = {place: f"{FEDERAL}#{name}" for name, place in records.items()}
    standard = ALLOWANCES["standard"]
    assert found == ({standard: own[standard]} if standard in own else {})


def test_of_two_delegations_none_is_named(rules: Rules) -> None:
    limited = ALLOWANCES["limited"]
    rules.federal([*OWN.items(), ("once_more", limited)])
    assert rules.repaired().keys() == {*ALLOWANCES.values()} - {limited}
    # What the page says stays as it is, if it is one of the two.
    written = f"{FEDERAL}#once_more"
    assert rules.repaired(_sets("limited", written))[limited] == written
    other = f"{FEDERAL}#{ALLOWANCES['standard']}_delegation"
    assert rules.repaired(_sets("limited", other))[limited] == other


@pytest.mark.parametrize("ending", ["", ".yaml"])
def test_a_record_that_leaves_this_allowance_to_the_state_stays(
    rules: Rules, ending: str
) -> None:
    """An older file for the paragraph may delegate the allowance too."""
    limited = ALLOWANCES["limited"]
    rules.federal(OWN)
    rules.federal({"limited_iii": limited}, "9/d/6/iii", ending)
    written = f"{FEDERAL}/d/6/iii{ending}#limited_iii"
    found = rules.repaired(_sets("limited", written))
    assert found == _each("{}_delegation") | {limited: written}
    assert "sets_limited" not in rules.said
    # So the page keeps every record that it had.
    after = rules.page.read_text()
    assert _source_relation_preservation_issues(rules.before, after) == []


@pytest.mark.parametrize(
    "written",
    [
        None,
        f"{FEDERAL}#not_there",
        f"{FEDERAL}/not/there#limited_iii",
        f"{FEDERAL}#{ALLOWANCES['standard']}_delegation",
        # A rule of this name that is no delegation.
        f"{FEDERAL}#{ALLOWANCES['limited']}",
    ],
)
def test_any_other_record_gives_way_to_the_right_one(rules: Rules, written) -> None:
    rules.federal(OWN)
    assert rules.repaired(_sets("limited", written)) == _each("{}_delegation")
    assert "sets_limited" in rules.said


def test_without_the_right_one_it_stays(rules: Rules) -> None:
    rules.federal(ALL_OF_THEM)
    written = f"{FEDERAL}#not_there"
    found = rules.repaired(_sets("limited", written))
    assert found == _each(SHARED) | {ALLOWANCES["limited"]: written}


@pytest.mark.parametrize("records", [OWN, {}])
def test_a_record_for_another_place_moves_with_its_delegation(
    rules: Rules, records
) -> None:
    place = "snap_utility_allowance_for_shelter_costs"
    rules.federal(records)
    page = _sets("limited", f"{FEDERAL}#{SHARED}", place)
    found = rules.repaired(page)
    assert found == (
        _each("{}_delegation") if records else {place: f"{FEDERAL}#{SHARED}"}
    )


def test_a_file_that_nobody_can_read_delegates_nothing(rules: Rules) -> None:
    rules.federal(OWN)
    older = rules.root / "us/regulations/7-cfr/273/9/d.yaml"
    older.parent.mkdir(parents=True)
    for content in (b"\xff\xfe", b"rules: [", b"- a list\n", b"rules: {a: 1}\n"):
        older.write_bytes(content)
        page = _sets("limited", f"{FEDERAL}/d#limited")
        assert rules.repaired(page) == _each("{}_delegation")
