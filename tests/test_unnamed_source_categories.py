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


@pytest.mark.parametrize(
    ("term", "named"),
    [
        ("anchor_purchase_price_after_rebate", True),
        # One word of a long name is a chance agreement.
        ("anchor_purchase_price_after_dealer_rebate_and_fee", False),
        # A term of another formula is no hint.
        (None, False),
    ],
)
def test_a_term_that_shares_a_word_with_the_category_can_name_it(term, named):
    source = "(a) Oars;\n(b) Sails;\n(c) Heavy iron anchors of any make."
    module = _module("oars", "sails", term or "wages")
    module["inputs"].append({"name": "anchor_purchase_price_after_rebate"})
    if term:
        module["inputs"].pop()
    expected = [] if named else ["Heavy iron anchors of any make"]
    assert _categories(module, source) == expected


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
        # The lead-in of the sentence, cut by its own commas.
        "In the month, under this rule, deduct oars, sails, ropes, or flags.",
        # "but" opens a remark, also between two members.
        "Deduct oars, but not hired ones, sails, ropes, or flags.",
        # A long clause between commas.
        "Deduct oars, which the member must show to the office with a signed "
        "receipt, sails, ropes, or flags.",
        # A marked paragraph, and a marked item that opens its own list.
        "(a) Oars;\n(b) Sails;\n(c) Ropes;\n(d) Flags;\n(e) Limits. It is annual.",
        "(a) Oars;\n(b) Sails;\n(c) Ropes;\n(d) Flags;\n(e) Hulls of (1) iron (2) oak",
        "(a) Oars;\n(b) Sails;\n(c) Ropes;\n(d) Flags;\n(e) Hulls: iron and oak",
    ],
)
def test_parts_of_a_sentence_and_paragraphs_are_not_categories(source):
    assert _categories(_module("oars", "sails", "ropes", "flags"), source) == []


def test_a_heading_does_not_open_a_list():
    source = "Boat costs\n\nUnder this rule, deduct oars, sails, ropes, or flags."
    assert _categories(_module("oars", "sails", "ropes", "flags"), source) == []


@pytest.mark.parametrize("lead", ["Deduct these costs: ", "Deduct the cost of\n\n"])
def test_the_first_member_after_a_colon_is_a_category(lead):
    source = lead + "anchors, oars, or sails."
    assert _categories(_module("oars", "sails"), source) == ["anchors"]


@pytest.mark.parametrize(
    "tail", ["\nCosts are counted once.", " \n\n(a) The office pays.", ""]
)
def test_text_after_a_marked_list_does_not_hide_its_last_member(tail):
    source = "(a) Oars;\n(b) Sails;\n(c) Ropes; and\n(d) Anchors." + tail
    assert _categories(_module("oars", "sails", "ropes"), source) == ["Anchors"]


def test_a_nested_list_is_a_series_of_its_own():
    source = (
        "(a) Boat costs:\n(i) oars;\n(ii) sails;\n(iii) anchors;\n(iv) ropes.\n"
        "(b) Wages.\n(c) Rent."
    )
    module = _module("oars", "sails", "ropes")
    assert _categories(module, source) == ["anchors"]


def test_commas_inside_parentheses_do_not_split_a_member():
    source = "Deduct: oars of hard ash wood, sails (jib, main, storm), or anchors."
    module = _module("oars", "anchors")
    assert _categories(module, source) == ["sails (jib, main, storm)"]


def test_a_number_that_closes_a_parenthesis_is_not_a_marker():
    source = "Deduct: oars, sails, ropes (Title 38, Chapter 31) or anchors."
    module = _module("oars", "sails", "ropes")
    assert _categories(module, source) == ["anchors"]


@pytest.mark.parametrize(("inputs", "count"), [(2, 0), (4, 2), (3, 0)])
def test_two_thirds_of_the_members_have_names(inputs, count):
    names = ("oars", "sails", "ropes", "flags")[:inputs]
    source = "Deduct: oars, sails, ropes, flags, hulls, or anchors."
    assert len(_categories(_module(*names, "wages"), source)) == count


def test_two_terms_have_members_of_their_own():
    module = _module(("gear", "Oars and sails."), "wages")
    assert _categories(module, "Deduct: oars, sails, or anchors.") == []


def test_less_than_half_of_the_words_is_no_name():
    source = "(a) Oars;\n(b) Sails;\n(c) Iron anchors bought new from dealers."
    module = _module("oars", "sails")
    module["inputs"].append({"name": "anchors_new_paid_early_cash"})
    assert _categories(module, source) == ["Iron anchors bought new from dealers"]


@pytest.mark.parametrize(
    ("name", "named"),
    [
        # Half of the words, each printed once.
        ("iron_anchors_bought_used", True),
        # One word of the three in both directions.
        ("anchors_paid_early", False),
        # The word that agrees is printed often, so it weighs little.
        ("iron_cost", False),
    ],
)
def test_half_of_the_weight_names_a_member(name, named):
    source = (
        "Iron is a metal. Iron rusts. Iron sinks.\n"
        "(a) Oars;\n(b) Sails;\n(c) Iron anchors bought new."
    )
    module = _module("oars", "sails", formula="oars + sails")
    module["inputs"].append({"name": name})
    assert _categories(module, source) == ([] if named else ["Iron anchors bought new"])


@pytest.mark.parametrize(("name", "word"), [("fee", "fees"), ("tax", "taxes")])
def test_a_short_plural_is_the_same_word(name, word):
    source = f"Count: wages, tips, or {word}."
    assert _categories(_module("wages", "tips", name), source) == []


def test_words_with_the_same_start_are_not_the_same_word():
    source = "Count: wages, tips, or contributions."
    assert _categories(_module("wages", "tips", "contract"), source) == [
        "contributions"
    ]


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


def test_a_module_past_the_work_bound_is_named_in_the_report(monkeypatch):
    monkeypatch.setattr(report, "MAX_COMPARISONS", 5)
    value = report.report(json.dumps(_module("oars", "sails")), SEPARATED)
    assert value["error"] == "WorkBoundError" and value["findings"] == []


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
