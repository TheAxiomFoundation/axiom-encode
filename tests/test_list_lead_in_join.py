"""complete-source-unit:list/lead-in-unjoined: a list lead-in joined to its items.

The fixtures are reduced shapes of refused and clean candidates, written in
neutral words; they hold no regulation text.
"""

from __future__ import annotations

import functools

import yaml

from axiom_encode.harness.list_lead_in_join import (
    CHECK_LIST_LEAD_IN_UNJOINED,
    list_lead_in_join_issues,
    read_source_lists,
)
from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

CITATION = "us-xx/manual/agency/chapter/topic/block-2"
CHECK_ID = "complete-source-unit:list/lead-in-unjoined"


def _rule(name, excerpts, formula, *, dtype="Judgment", kind="derived"):
    return {
        "name": name,
        "kind": kind,
        "entity": "Household",
        "dtype": dtype,
        "period": "Month",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": excerpt,
                        },
                    }
                    for excerpt in excerpts
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }


def _payload(*rules):
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "rules": list(rules),
    }


def _forms(payload, source):
    issues = list_lead_in_join_issues(
        payload, source.strip(), corpus_citation_path=CITATION
    )
    assert all(issue.check == CHECK_ID for issue in issues)
    return [issue.found for issue in issues]


# -- known-bad shapes ------------------------------------------------------------

# A conjunctive list whose items are split over a gate and a count (the shape of
# the refused utility-allowance unit).
ALLOWANCE_SOURCE = """
Costs billed apart from rent on a regular basis are used to set the widget allowance for the group.

The amount of the widget allowance is set by all of the following:

● A duty to pay qualifying widget costs

● Checked qualifying widget costs

● The size of the group

NOTE Members who are barred still count toward the size of the group.

Groups billed apart get one of the following allowances:

● Full allowance

The group gets the full allowance when it pays a heating cost.
"""

ALLOWANCE_GATE = _rule(
    "widget_costs_usable",
    [
        "Costs billed apart from rent on a regular basis are used to set the "
        "widget allowance for the group.",
        "A duty to pay qualifying widget costs",
        "Checked qualifying widget costs",
    ],
    "owes_widget_costs and widget_costs_checked",
)
ALLOWANCE_SIZE = _rule(
    "widget_group_size",
    [
        "The size of the group",
        "Members who are barred still count toward the size of the group.",
    ],
    "group_member_count",
    dtype="Count",
)


def test_a_conjunctive_list_split_over_two_unjoined_rules_is_refused():
    assert _forms(_payload(ALLOWANCE_GATE, ALLOWANCE_SIZE), ALLOWANCE_SOURCE) == [
        "split"
    ]


# The lead-in is the last sentence of its paragraph, an annotation sits between
# the items, and the consumer reads a raw input instead of the item rules (the
# shape of the clean residency candidates).
HOME_SOURCE = """
Living in the state is a condition of the program.

A person may live in the state and still not meet the home rule. Meeting the home rule includes all of the following:

● When a person makes the state the lasting home.

NOTE No minimum stay is needed.

● A person may meet the home rule on the day of arrival.

● When away for a while, a person means to come back.

Once the home rule is met, the person keeps it until a new home is made elsewhere.
"""

HOME_RESIDENT = _rule(
    "state_resident",
    [
        "When a person makes the state the lasting home.",
        "When away for a while, a person means to come back.",
        "Once the home rule is met, the person keeps it until a new home is "
        "made elsewhere.",
    ],
    "made_lasting_home and (not away_for_a_while or means_to_come_back)",
)
HOME_MINIMUM_STAY = _rule(
    "minimum_stay_required",
    [
        "No minimum stay is needed.",
        "A person may meet the home rule on the day of arrival.",
    ],
    "false",
)
HOME_CONSUMER = _rule(
    "program_home_rule_met",
    ["Living in the state is a condition of the program."],
    "home_rule_met_on_application_day",
)


def test_a_last_sentence_lead_in_with_an_annotation_between_items_is_refused():
    payload = _payload(HOME_RESIDENT, HOME_MINIMUM_STAY, HOME_CONSUMER)
    assert _forms(payload, HOME_SOURCE) == ["split"]


# A "for such cases, all of the following apply" list whose two items are
# encoded as four separate duties that cite no lead-in.
CASES_SOURCE = """
Only the first part month is payable in some requests.

For such cases, all of the following apply:

● Deny the part month and send a notice.

● Approve the later months and note that the first month is not paid.
"""


def test_a_conjunctive_list_encoded_as_four_separate_duties_is_refused():
    payload = _payload(
        _rule("part_month_denied", ["Deny the part month"], "only_part_month"),
        _rule("denial_notice_sent", ["send a notice."], "only_part_month"),
        _rule("later_months_approved", ["Approve the later months"], "later_ok"),
        _rule(
            "first_month_unpaid_noted",
            ["note that the first month is not paid."],
            "later_ok",
        ),
    )
    assert _forms(payload, CASES_SOURCE) == ["split"]


# An unread Judgment cites only a lead-in, while the item rules have no read
# path to it (a gate that governs nothing).
CHOICE_SOURCE = """
Groups billed apart get one of the following allowances:

● Full allowance when a heating cost is paid

● Part allowance when two other costs are paid

● Phone allowance when only a phone cost is paid
"""

CHOICE_GATE = _rule(
    "allowance_choice_applies",
    ["Groups billed apart get one of the following allowances:"],
    "billed_apart",
)
CHOICE_ITEMS = (
    _rule("full_allowance", ["Full allowance when a heating cost is paid"], "a"),
    _rule("part_allowance", ["Part allowance when two other costs are paid"], "b"),
    _rule("phone_allowance", ["Phone allowance when only a phone cost is paid"], "c"),
)


def test_an_unread_gate_on_a_lead_in_with_unjoined_item_rules_is_refused():
    assert _forms(_payload(CHOICE_GATE, *CHOICE_ITEMS), CHOICE_SOURCE) == [
        "unread-gate"
    ]


def test_the_refusal_is_typed_and_reaches_the_complete_source_gate():
    analysis = analyze_complete_source_unit(
        yaml.safe_dump(_payload(ALLOWANCE_GATE, ALLOWANCE_SIZE), sort_keys=False),
        ALLOWANCE_SOURCE,
        corpus_citation_path=CITATION,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )
    found = [
        issue
        for issue in analysis.issues
        if getattr(issue, "check", None) == CHECK_LIST_LEAD_IN_UNJOINED.id
    ]
    assert len(found) == 1
    assert (
        "The amount of the widget allowance is set by all of the following:"
        in (found[0])
    )
    assert found[0].subject.citation == CITATION


# -- known-good shapes -----------------------------------------------------------


def test_a_rule_that_reads_every_item_rule_joins_the_list():
    joiner = _rule(
        "widget_allowance_basis_met",
        ["Costs billed apart from rent on a regular basis"],
        "widget_costs_usable and widget_group_size > 0",
    )
    payload = _payload(ALLOWANCE_GATE, ALLOWANCE_SIZE, joiner)
    assert _forms(payload, ALLOWANCE_SOURCE) == []


def test_the_rule_that_cites_the_lead_in_and_reads_the_items_joins_the_list():
    joiner = _rule(
        "home_rule_met",
        ["Meeting the home rule includes all of the following:"],
        "state_resident and not minimum_stay_required",
    )
    payload = _payload(HOME_RESIDENT, HOME_MINIMUM_STAY, HOME_CONSUMER, joiner)
    assert _forms(payload, HOME_SOURCE) == []


def test_a_one_of_list_split_over_rules_is_not_a_conjunction():
    assert _forms(_payload(*CHOICE_ITEMS), CHOICE_SOURCE) == []


def test_a_list_whose_items_are_all_in_one_rule_is_joined():
    single = _rule(
        "widget_allowance_basis_met",
        [
            "A duty to pay qualifying widget costs",
            "Checked qualifying widget costs",
            "The size of the group",
        ],
        "owes_widget_costs and widget_costs_checked and group_member_count > 0",
    )
    other = _rule(
        "full_allowance",
        ["The group gets the full allowance when it pays a heating cost."],
        "pays_heating",
    )
    assert _forms(_payload(single, other), ALLOWANCE_SOURCE) == []


def test_item_rules_that_each_cite_the_lead_in_apply_it_themselves():
    source = """
When the group applies through a helper, all of the following apply:

● The helper receives the benefit.

● The benefit is spent on meals the helper serves.

● The group counts as one person.
"""
    lead = "When the group applies through a helper, all of the following apply:"
    payload = _payload(
        _rule("helper_receives", [lead, "The helper receives the benefit."], "h"),
        _rule(
            "spent_on_served_meals",
            [lead, "The benefit is spent on meals the helper serves."],
            "h",
        ),
        _rule("counts_as_one", [lead, "The group counts as one person."], "h"),
    )
    assert _forms(payload, source) == []


def test_a_gate_read_by_the_item_rules_governs_them():
    items = tuple(
        {
            **rule,
            "versions": [
                {"effective_from": "2026-01-01", "formula": "allowance_choice_applies"}
            ],
        }
        for rule in CHOICE_ITEMS
    )
    assert _forms(_payload(CHOICE_GATE, *items), CHOICE_SOURCE) == []


def test_item_rules_that_cite_the_lead_in_are_joined_beside_an_unread_gate():
    lead = "Groups billed apart get one of the following allowances:"
    items = tuple(
        {
            **rule,
            "metadata": {
                "proof": {
                    "atoms": [
                        *rule["metadata"]["proof"]["atoms"],
                        {
                            "path": "versions[0].formula",
                            "kind": "condition",
                            "source": {
                                "corpus_citation_path": CITATION,
                                "excerpt": lead,
                            },
                        },
                    ]
                }
            },
        }
        for rule in CHOICE_ITEMS
    )
    assert _forms(_payload(CHOICE_GATE, *items), CHOICE_SOURCE) == []


def test_a_gate_that_another_rule_reads_is_not_an_unread_gate():
    reader = _rule(
        "allowance_selected",
        ["Full allowance when a heating cost is paid"],
        "allowance_choice_applies",
    )
    payload = _payload(CHOICE_GATE, *CHOICE_ITEMS, reader)
    assert _forms(payload, CHOICE_SOURCE) == []


def test_a_lead_in_printed_twice_is_not_evidence_of_a_gate():
    source = """
(1) A person who is:

(i) Born in the first place; or

(ii) A member of the first group.

(2) A person who is:

(i) Part of the second group; or

(ii) The spouse of a second group member.
"""
    payload = _payload(
        _rule(
            "first_status",
            ["A person who is:"],
            "born_in_first_place or member_of_first_group",
        ),
        _rule("second_group_part", ["Part of the second group; or"], "a"),
        _rule("second_group_spouse", ["The spouse of a second group member."], "b"),
    )
    assert _forms(payload, source) == []


def test_a_gate_that_also_cites_text_after_the_lead_in_is_not_a_gate():
    # The skipped letter "E" and the unmarked paragraph end the local run
    # early; the gate's own excerpt after the lead-in keeps it out.
    source = """
The sponsor's income is not counted for the following people:

A. People in the sponsor's group;

B. People sponsored by a body.

The rule for the next people lasts a year.

C. People who were harmed.
"""
    payload = _payload(
        _rule(
            "harmed_exclusion",
            [
                "The sponsor's income is not counted for the following people:",
                "People who were harmed.",
            ],
            "was_harmed",
        ),
        _rule("group_exclusion", ["People in the sponsor's group;"], "a"),
        _rule("body_exclusion", ["People sponsored by a body."], "b"),
    )
    assert _forms(payload, source) == []


# -- the local list reading ------------------------------------------------------


def test_lists_are_read_from_the_colon_and_the_item_markers():
    lists = read_source_lists(ALLOWANCE_SOURCE.strip())
    text = ALLOWANCE_SOURCE.strip()
    leads = [text[start:end] for start, end in (item.lead_in for item in lists)]
    assert leads == [
        "The amount of the widget allowance is set by all of the following:",
        "Groups billed apart get one of the following allowances:",
    ]
    assert [len(item.items) for item in lists] == [3, 1]
    assert [item.conjunctive for item in lists] == [True, False]


def test_a_sibling_of_a_higher_outline_level_ends_the_run():
    source = """
(b) The amounts are set as follows:

(1) The first amount.

(i) A detail of the first amount.

(ii) Another detail.

(2) The second amount.

(c) Another paragraph.
"""
    (only,) = read_source_lists(source.strip())
    text = source.strip()
    assert [text[start:end] for start, end in only.items] == [
        "The first amount.\n\n(i) A detail of the first amount.\n\n"
        "(ii) Another detail.",
        "The second amount.",
    ]


def test_a_paragraph_that_ends_without_a_colon_is_not_a_lead_in():
    source = """
The amount of the allowance is set by all of the following.

● A duty to pay

● The size of the group
"""
    assert read_source_lists(source.strip()) == ()
