"""The report of source categories that no input names. All texts are synthetic."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from axiom_encode import unnamed_source_categories as report
from axiom_encode.run_log_export import _gate_events_from_metrics


def _module(*inputs: str | tuple[str, str], formula: str | None = None, **extra):
    declared = [
        {"name": item}
        if isinstance(item, str)
        else dict(name=item[0], description=item[1])
        for item in inputs
    ]
    names = [entry["name"] for entry in declared]
    return {
        "inputs": declared,
        "rules": [
            {
                "name": "total",
                "kind": "derived",
                "versions": [{"formula": formula or " + ".join(names)}],
            }
        ],
        **extra,
    }


def _categories(module, source):
    return [f.category for f in report.unnamed_source_categories(module, source)]


SEPARATED = "Deduct the cost of oars, sails, or anchors."
MARKED = (
    "Boat costs are:\n(a) Oars;\n(b) Sails;\n(c) Anchors bought second hand; and\n"
    "(d) Ropes.\nCosts are counted once."
)
FLATTENED = (
    "Boat costs may include: Oar costs Sail repairs Any late (overdue) fees Rope sets"
)
OTHER = ("other_boat_costs", "Any other cost of the boat.")


@pytest.mark.parametrize(
    ("source", "inputs", "category"),
    [
        (SEPARATED, ("oars", "anchors_cost", OTHER), "sails"),
        (SEPARATED.replace(", or", " or"), ("oars", "anchors_cost", OTHER), "sails"),
        (MARKED, ("oars", "sails", "ropes", OTHER), "Anchors bought second hand"),
        (
            FLATTENED,
            ("oar_costs", "sail_repairs", "rope_sets", OTHER),
            "Any late (overdue) fees",
        ),
    ],
)
def test_reports_the_category_that_a_general_input_hides(source, inputs, category):
    (finding,) = report.unnamed_source_categories(_module(*inputs), source)
    assert finding.category == category
    assert " ".join(source[finding.start : finding.end].split()) == category
    assert OTHER[0] not in finding.named_by and finding.rule == "total"


def test_reports_a_category_that_is_lost_without_a_general_input():
    assert _categories(_module("oars", "sails"), SEPARATED) == ["anchors"]


@pytest.mark.parametrize(
    "named",
    [
        "anchors",
        "anchor_cost",
        ("other_boat_costs", "Anchors, and any other cost of the boat."),
    ],
)
def test_a_name_or_a_description_that_names_the_category_ends_the_finding(named):
    assert _categories(_module("oars", "sails", named), SEPARATED) == []


def test_a_term_that_shares_a_word_only_with_the_category_names_it():
    source = SEPARATED.replace("anchors", "heavy iron anchors of any make")
    inputs = ("oars", "sails", "anchor_purchase_price_after_dealer_rebate")
    assert _categories(_module(*inputs), source) == []


def test_a_hyphen_does_not_hide_a_name():
    source = "Count fees of a college, a university, or a post-secondary school."
    inputs = ("college_fees", "university_fees", "postsecondary_school_fees")
    assert _categories(_module(*inputs), source) == []


@pytest.mark.parametrize(
    "extra",
    [
        {"imports": ["us:statutes/1/2#anchors"]},
        {"relations": [{"name": "anchors"}]},
        {"module": {"deferred_outputs": [{"output": "x#anchors", "reason": "Later."}]}},
    ],
)
def test_other_names_of_the_module_count(extra):
    assert _categories(_module("oars", "sails", **extra), SEPARATED) == []


def test_a_derived_total_that_repeats_the_word_does_not_count():
    module = _module("oars", "sails")
    module["rules"][0]["name"] = "oars_sails_and_anchors"
    assert _categories(module, SEPARATED) == ["anchors"]


@pytest.mark.parametrize(
    "formula",
    ["max(oars, sails)", "oars or sails", "oars - sails", "if oars: sails else: 0"],
)
def test_only_a_sum_spreads_a_list(formula):
    assert _categories(_module("oars", "sails", formula=formula), SEPARATED) == []


@pytest.mark.parametrize(
    "formula",
    [
        "fee - rebate + oars + sails",
        "max(0, oars + sails)",
        "if x: oars + sails else: 0",
    ],
)
def test_a_sum_inside_a_formula_is_read(formula):
    module = _module("oars", "sails", formula=formula)
    assert _categories(module, SEPARATED) == ["anchors"]


def test_a_list_that_the_module_does_not_spread_is_not_reported():
    source = "Deduct the cost of oars, buoys, flags, ropes, or anchors."
    assert _categories(_module("oars", "ropes"), source) == []
    assert _categories(_module("boat_costs", "wages"), SEPARATED) == []


@pytest.mark.parametrize(
    "source",
    [
        "Deduct, under this rule, the cost of oars, sails, or oars and sails.",
        "Costs include, but are not limited to, oars, sails, or oars and sails.",
        "Deduct oars, sails, which the member must show to the office each and every "
        "month with a signed receipt from the seller, or oars and sails.",
        "(a) Oars;\n(b) Sails;\n(c) Limits. The office applies the limit. It is annual.",
    ],
)
def test_parts_of_a_sentence_and_paragraphs_are_not_categories(source):
    assert _categories(_module("oars", "sails"), source) == []


def test_an_outline_of_paragraphs_is_not_a_list():
    source = (
        "(1) Oars are deducted. The cost is annual.\n(2) Sails are deducted. The cost "
        "is annual.\n(3) Anchors"
    )
    assert _categories(_module("oars", "sails"), source) == []


def test_a_qualifier_of_the_amount_is_not_a_category():
    source = "Deduct the reasonable costs paid by the member: oars, sails, or anchors."
    assert _categories(_module("oars", "sails", "anchors"), source) == []


@pytest.mark.parametrize(
    "content", ["", "- a", "inputs: 3\nrules: x", "a: [", "rules: [1]"]
)
def test_a_broken_module_gives_a_report_and_no_exception(content):
    assert report.report(content, SEPARATED)["findings"] == []


def test_an_error_is_named_in_the_report():
    assert report.report("a: [", SEPARATED)["error"] == "ParserError"


def test_a_source_past_the_bound_has_no_findings():
    long = SEPARATED + " " * report.MAX_SOURCE_CHARS
    assert _categories(_module("oars", "sails"), long) == []


def test_the_switch_is_off():
    assert report.REPORT_UNNAMED_SOURCE_CATEGORIES is False


def _ci_event(**values):
    metrics = SimpleNamespace(ci_pass=True, **values)
    (event,) = [
        e for e in _gate_events_from_metrics(metrics) if e["stage"] == "gate.ci"
    ]
    return event


def test_the_run_log_gets_positions_and_no_source_text():
    value = report.report(json.dumps(_module("oars", "sails")), SEPARATED)
    event = _ci_event(**{report.METRICS_ATTR: value})
    logged = event["attrs"][report.METRICS_ATTR]
    assert logged["count"] == 1 and "category" not in logged["findings"][0]
    assert logged["findings"][0]["start"] == SEPARATED.index("anchors")
    assert "anchors" not in json.dumps(event["attrs"])
    assert event["status"] == _ci_event()["status"] and event["findings"] == []


def test_the_run_log_event_is_unchanged_without_a_report():
    assert "attrs" not in _ci_event()


def test_command(tmp_path, capsys):
    (tmp_path / "m.yaml").write_text(json.dumps(_module("oars", "sails")))
    (tmp_path / "s.txt").write_text(SEPARATED)
    assert report.main([str(tmp_path / "m.yaml"), str(tmp_path / "s.txt")]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert [f["category"] for f in printed["findings"]] == ["anchors"]
