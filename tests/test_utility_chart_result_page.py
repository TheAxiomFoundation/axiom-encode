"""A SNAP utility chart and its result page in a temporary State checkout."""

import pytest
import yaml

from axiom_encode.harness.validator_pipeline import find_delegated_policy_setting_issues

KEY = "utility_result_handed_over_by"
CHART = "us-nh:policies/snap/chart"
PAGE = "us-nh:policies/snap/result#allowance"
AMOUNT = "snap_telephone_standard"
FEDERAL = "us:regulations/7-cfr/273/9#snap_"
TARGET = FEDERAL + "utility_allowance_for_shelter_costs"


@pytest.fixture
def checkout(tmp_path):
    folder = tmp_path / "rulespec-us" / "us-nh" / "policies" / "snap"
    folder.mkdir(parents=True)
    chart = {
        "format": "rulespec/v1",
        "module": {KEY: PAGE},
        "rules": [
            {
                "name": AMOUNT,
                "kind": "parameter",
                "dtype": "Money",
                "versions": [{"formula": "31"}],
            },
            {
                "name": "snap_standard_utility_allowance",
                "kind": "parameter",
                "dtype": "Money",
                "versions": [{"values": {1: 42, 2: 55}}],
            },
        ],
    }
    page = {
        "format": "rulespec/v1",
        "imports": [CHART],
        "rules": [
            {
                "name": "allowance",
                "kind": "derived",
                "dtype": "Money",
                "formula": AMOUNT,
            },
            {
                "name": "handover",
                "kind": "source_relation",
                "source_relation": {
                    "type": "sets",
                    "target": TARGET,
                    "value": PAGE,
                    "basis": {
                        "delegation": FEDERAL
                        + "state_standard_utility_allowance_delegation"
                    },
                },
            },
        ],
    }

    def check():
        if page:
            with (folder / "result.yaml").open("x") as stream:
                yaml.safe_dump(page, stream)
        return find_delegated_policy_setting_issues(
            yaml.safe_dump(chart), rules_file=folder / "chart.yaml"
        )

    return chart, page, check


@pytest.mark.parametrize("fragment", ["", "#" + AMOUNT])
@pytest.mark.parametrize(
    "target",
    [
        TARGET,
        FEDERAL + "standard_utility_allowance_state_option",
        FEDERAL + "limited_utility_allowance_state_option",
        FEDERAL + "individual_utility_allowance_state_option",
    ],
)
def test_chart_passes(checkout, fragment, target):
    _, page, check = checkout
    page["imports"] = [CHART + fragment]
    page["rules"][1]["source_relation"]["target"] = target
    assert check() == []


def assert_original_findings(issues):
    assert len(issues) == 2
    assert all(
        issue.startswith("Delegated policy setting missing source_relation:")
        for issue in issues
    )
    assert "standard utility allowance" in issues[0]
    assert "individual utility allowance" in issues[1]


def test_no_key(checkout):
    chart, _, check = checkout
    del chart["module"][KEY]
    assert_original_findings(check())


def test_one_derived_among_nine_parameters(checkout):
    chart, _, check = checkout
    chart["rules"].extend(
        dict(chart["rules"][0], name=f"{AMOUNT}_{i}") for i in range(8)
    )
    chart["rules"][-1]["kind"] = "derived"
    assert_original_findings(check())


@pytest.mark.parametrize(
    "change",
    [
        {"versions": []},
        {"versions": [{}]},
        {"versions": [{"formula": "31"}, {"formula": "income"}]},
        {"versions": [{"values": {}}]},
        {"versions": [{"values": {1: 33, 2: "other_rule"}}]},
        {"formula": "input.amount"},
        {"versions": [{"values": {1: 44}, "formula": "fact"}]},
    ],
)
def test_not_printed(checkout, change):
    chart, _, check = checkout
    chart["rules"][0].update(change)
    assert_original_findings(check())


@pytest.mark.parametrize(
    "reference",
    [
        None,
        [PAGE],
        3,
        "",
        " ",
        PAGE.replace("us-nh", "us-ma"),
        PAGE.replace("us-nh", "us"),
        PAGE.split("#")[0],
        CHART + "#" + AMOUNT,
        "us-nh:policies/../result#rule",
        PAGE + " extra",
    ],
)
def test_bad_reference(checkout, reference):
    chart, _, check = checkout
    chart["module"][KEY] = reference
    (issue,) = check()
    assert KEY in issue and "different page" in issue


def test_missing_page(checkout):
    _, page, check = checkout
    page.clear()
    (issue,) = check()
    assert PAGE in issue and "present" in issue and "first" in issue


@pytest.mark.parametrize(
    "change",
    [
        None,
        {"value": " "},
        {"type": "implements"},
        {"target": FEDERAL + "income"},
        {"basis": {}},
        {"basis": {"delegation": " "}},
        {"basis": {"delegation": 42}},
    ],
)
def test_missing_setting(checkout, change):
    _, page, check = checkout
    if change is None:
        page["rules"].pop()
    else:
        page["rules"][1]["source_relation"].update(change)
    (issue,) = check()
    assert PAGE in issue and "sets" in issue and "basis.delegation" in issue


@pytest.mark.parametrize("field", ["format", "kind"])
def test_wrong_record_shape(checkout, field):
    _, page, check = checkout
    if field == "format":
        del page["format"]
    else:
        page["rules"][1]["kind"] = "derived"
    (issue,) = check()
    assert PAGE in issue and "sets" in issue


@pytest.mark.parametrize(
    "imports", [[], [CHART + "-other"], [CHART.replace("us-nh", "us-ma")]]
)
def test_missing_import(checkout, imports):
    _, page, check = checkout
    page["imports"] = imports
    (issue,) = check()
    assert PAGE in issue and "must import" in issue and CHART in issue
