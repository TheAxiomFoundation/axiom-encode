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


def _sets(kind: str, delegation: str | None, place: str | None = None, **other) -> dict:
    """The page's record for one allowance. Without a delegation it has no basis."""
    basis = {"basis": {"delegation": delegation}} if delegation else {}
    target, value = f"{FEDERAL}#{place or ALLOWANCES[kind]}", f"{PAGE}#{AMOUNTS[kind]}"
    relation = {"type": "sets", "target": target, "value": value, **basis, **other}
    return _record(f"sets_{kind}", **relation)


class Rules:
    """A federal file, other files with records, and a State's new page."""

    def __init__(self, folder: Path) -> None:
        self.root = folder / "rulespec-us"
        self.out = folder / "out"
        self.page = self.out / "runner/policies/dhhs/allowances.yaml"
        (self.root / "us-nc").mkdir(parents=True)

    def file(self, path: str, *rules: dict) -> None:
        file = self.root / f"{path}.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(yaml.safe_dump({"format": "rulespec/v1", "rules": [*rules]}))

    def federal(self, records, *more: dict) -> None:
        pairs = records.items() if isinstance(records, dict) else records
        rules = [_delegates(name, place) for name, place in pairs]
        places = [_amount(place, "0") for place in ALLOWANCES.values()]
        self.file("us/regulations/7-cfr/273/9", *rules, *more, *places)

    def repaired(self, *sets: dict) -> list[tuple[str, str | None]]:
        """Each place that the page sets, and what it names for it, after the repair."""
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
        return _sorted(
            (body["target"].partition("#")[2], body.get("basis", {}).get("delegation"))
            for rule in yaml.safe_load(self.page.read_text())["rules"]
            if (body := rule.get("source_relation"))
        )


def _delegates(name: str, place: str, ending: str = "") -> dict:
    return _record(name, type="delegates", target=f"{FEDERAL}{ending}#{place}")


def _sorted(pairs) -> list[tuple[str, str | None]]:
    return sorted(pairs, key=str)


@pytest.fixture
def rules(tmp_path: Path) -> Rules:
    return Rules(tmp_path)


STANDARD, LIMITED = ALLOWANCES["standard"], ALLOWANCES["limited"]
TOTAL = ALL_OF_THEM[SHARED]
#: What a repaired page names if the federal file has a record for each allowance.
EACH_ITS_OWN = {place: f"{FEDERAL}#{place}_delegation" for place in ALLOWANCES.values()}
ONE_FOR_ALL = {place: f"{FEDERAL}#{SHARED}" for place in ALLOWANCES.values()}


def _pairs(named: dict, *more: tuple) -> list[tuple[str, str | None]]:
    return _sorted([*named.items(), *more])


def test_a_new_record_names_the_delegation_of_its_allowance(rules: Rules) -> None:
    rules.federal(OWN)
    assert rules.repaired() == _pairs(EACH_ITS_OWN)


def test_a_new_record_names_the_shared_delegation(rules: Rules) -> None:
    rules.federal(ALL_OF_THEM | {"self_employment_delegation": "self_employment_cost"})
    assert rules.repaired() == _pairs(ONE_FOR_ALL)


@pytest.mark.parametrize(
    "records",
    [
        {},
        # The shared name, for one allowance or for something else.
        {SHARED: STANDARD},
        {SHARED: "self_employment_cost"},
        # What the three come to, under another name or twice.
        {"another": TOTAL},
        ALL_OF_THEM | {"another": TOTAL},
        # One of the three has a record of its own already.
        ALL_OF_THEM | {"own": STANDARD},
    ],
)
def test_nobody_invents_a_delegation(rules: Rules, records) -> None:
    rules.federal(records)
    own = {place: f"{FEDERAL}#{name}" for name, place in records.items()}
    assert rules.repaired() == _pairs({k: v for k, v in own.items() if k == STANDARD})


def test_only_a_delegation_leaves_anything_to_the_state(rules: Rules) -> None:
    without = {name: place for name, place in OWN.items() if place != LIMITED}
    cites = _record("cites_it", type="cites", target=f"{FEDERAL}#{LIMITED}")
    rules.federal(without, cites)
    named = {k: v for k, v in EACH_ITS_OWN.items() if k != LIMITED}
    assert rules.repaired() == _pairs(named)
    written = f"{FEDERAL}#cites_it"
    assert rules.repaired(_sets("limited", written)) == _pairs(
        named, (LIMITED, written)
    )
    rules.federal(OWN, cites)
    assert rules.repaired(_sets("limited", written)) == _pairs(EACH_ITS_OWN)


def test_of_two_delegations_none_is_named(rules: Rules) -> None:
    rules.federal([*OWN.items(), ("once_more", LIMITED)])
    others = {k: v for k, v in EACH_ITS_OWN.items() if k != LIMITED}
    assert rules.repaired() == _pairs(others)
    # What the page says stays as it is, if it is one of the two, and if it isn't.
    for written in (f"{FEDERAL}#once_more", EACH_ITS_OWN[STANDARD]):
        found = rules.repaired(_sets("limited", written))
        assert found == _pairs(others, (LIMITED, written))


@pytest.mark.parametrize("ending", ["", ".yaml"])
@pytest.mark.parametrize("place", [None, TOTAL])
def test_a_federal_record_that_leaves_this_allowance_to_the_state_stays(
    rules: Rules, place: str | None, ending: str
) -> None:
    """An older file for the paragraph may delegate it too. That holds for a page that
    sets the total, and is moved to the allowance, as well."""
    rules.federal(OWN)
    rules.file(
        "us/regulations/7-cfr/273/9/d", _delegates("by_paragraph", LIMITED, ending)
    )
    written = f"{FEDERAL}/d{ending}#by_paragraph"
    found = rules.repaired(_sets("limited", written, place))
    assert found == _pairs(EACH_ITS_OWN | {LIMITED: written})
    # So the page keeps every record that it had.
    if place is None:
        assert "sets_limited" not in rules.said
        after = rules.page.read_text()
        assert _source_relation_preservation_issues(rules.before, after) == []


@pytest.mark.parametrize("place", [None, TOTAL])
@pytest.mark.parametrize(
    "other",
    [
        {},
        {"basis": "a word"},
        {"basis": {"delegation": f"{FEDERAL}#not_there"}},
        {"basis": {"delegation": f"{FEDERAL}/not/there#by_paragraph"}},
        {"basis": {"delegation": EACH_ITS_OWN[STANDARD]}},
        # A rule of this name that is no record.
        {"basis": {"delegation": f"{FEDERAL}#{LIMITED}"}},
        # A State can't leave the allowance to itself.
        {"basis": {"delegation": "us-nc:regulations/fns/standards#limited"}},
    ],
)
def test_any_other_record_gives_way_to_the_right_one(
    rules: Rules, place: str | None, other: dict
) -> None:
    rules.federal(OWN)
    rules.file("us-nc/regulations/fns/standards", _delegates("limited", LIMITED))
    assert rules.repaired(_sets("limited", None, place, **other)) == _pairs(
        EACH_ITS_OWN
    )
    assert "sets_limited" in rules.said


def test_each_record_for_an_allowance_gets_the_right_one(rules: Rules) -> None:
    rules.federal(OWN)
    right, *wrong = (
        _sets("limited", EACH_ITS_OWN.get(p)) for p in (LIMITED, STANDARD, None)
    )
    for n, record in enumerate(wrong):
        record["name"] = f"wrong_{n}"
    wrong[0]["source_relation"]["basis"]["note"] = "kept"
    # A record for something else keeps what it says.
    about = {"target": f"{FEDERAL}#self_employment_cost", "value": f"{PAGE}#cost"}
    written = f"{FEDERAL}#not_there"
    other = _record("other", type="sets", **about, basis={"delegation": written})
    found = rules.repaired(other, right, *wrong)
    limited = (LIMITED, EACH_ITS_OWN[LIMITED])
    more = limited, limited, ("self_employment_cost", written)
    assert found == _pairs(EACH_ITS_OWN, *more)
    assert {"wrong_0", "wrong_1"} <= {*rules.said}
    assert not {"other", "sets_limited"} & {*rules.said}
    assert "note: kept" in rules.page.read_text()


def test_without_the_right_one_it_stays(rules: Rules) -> None:
    rules.federal(ALL_OF_THEM)
    written = f"{FEDERAL}#not_there"
    found = rules.repaired(_sets("limited", written))
    assert found == _pairs(ONE_FOR_ALL | {LIMITED: written})


def test_a_record_that_is_moved_names_the_shared_delegation(rules: Rules) -> None:
    """It named a State's record until then. No record is for its allowance alone."""
    rules.federal(ALL_OF_THEM)
    rules.file("us-nc/regulations/fns/standards", _delegates("limited", LIMITED))
    written = "us-nc:regulations/fns/standards#limited"
    assert rules.repaired(_sets("limited", written, TOTAL)) == _pairs(ONE_FOR_ALL)


def test_a_record_for_the_total_stays_if_no_record_is_right(rules: Rules) -> None:
    rules.federal({})
    written = f"{FEDERAL}#{SHARED}"
    assert rules.repaired(_sets("limited", written, TOTAL)) == [(TOTAL, written)]


def test_a_file_that_nobody_can_read_delegates_nothing(rules: Rules) -> None:
    rules.federal(OWN)
    rules.file("us/regulations/7-cfr/273/9/d")
    older = rules.root / "us/regulations/7-cfr/273/9/d.yaml"
    for content in (b"\xff\xfe", b"rules: [", b"- a list\n", b"rules: {a: 1}\n"):
        older.write_bytes(content)
        page = _sets("limited", f"{FEDERAL}/d#limited")
        assert rules.repaired(page) == _pairs(EACH_ITS_OWN)
