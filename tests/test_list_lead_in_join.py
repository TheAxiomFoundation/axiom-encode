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

# A conjunctive list whose items are split over two condition rules that no
# rule reads together and that cite no lead-in.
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
ALLOWANCE_SIZE_JUDGMENT = _rule(
    "widget_group_sized",
    [
        "The size of the group",
        "Members who are barred still count toward the size of the group.",
    ],
    "group_member_count_known",
)
ALLOWANCE_SIZE_COUNT = _rule(
    "widget_group_size",
    [
        "The size of the group",
        "Members who are barred still count toward the size of the group.",
    ],
    "group_member_count",
    dtype="Count",
)


def test_a_conjunctive_list_split_over_two_unjoined_conditions_is_refused():
    payload = _payload(ALLOWANCE_GATE, ALLOWANCE_SIZE_JUDGMENT)
    assert _forms(payload, ALLOWANCE_SOURCE) == ["split"]


# The lead-in is the last sentence of its paragraph, an annotation sits between
# the items, and the consumer reads a raw input instead of the item rules.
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
HOME_ARRIVAL = _rule(
    "home_rule_met_on_arrival",
    ["A person may meet the home rule on the day of arrival."],
    "arrived_in_state",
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
    payload = _payload(HOME_RESIDENT, HOME_ARRIVAL, HOME_CONSUMER)
    assert _forms(payload, HOME_SOURCE) == ["split"]


# A "for such cases, all of the following apply" list whose two items are
# encoded as four separate duties that read raw inputs and cite no lead-in.
CASES_SOURCE = """
Only the first part month is payable in some requests. For such cases, all of the following apply:

● Deny the part month and send a notice.

● Approve the later months and note that the first month is not paid.
"""

CASES_DUTIES = (
    _rule("part_month_denied", ["Deny the part month"], "only_part_month"),
    _rule("denial_notice_sent", ["send a notice."], "only_part_month"),
    _rule("later_months_approved", ["Approve the later months"], "later_ok"),
    _rule(
        "first_month_unpaid_noted",
        ["note that the first month is not paid."],
        "later_ok",
    ),
)


def test_a_conjunctive_list_encoded_as_four_separate_duties_is_refused():
    assert _forms(_payload(*CASES_DUTIES), CASES_SOURCE) == ["split"]


def test_a_rule_that_cites_the_lead_in_without_a_read_path_does_not_join():
    citer = _rule(
        "such_case_steps_apply",
        ["For such cases, all of the following apply:"],
        "only_part_month",
    )
    assert _forms(_payload(citer, *CASES_DUTIES), CASES_SOURCE) == ["split"]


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
        yaml.safe_dump(_payload(*CASES_DUTIES), sort_keys=False),
        CASES_SOURCE,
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
    assert "For such cases, all of the following apply:" in found[0]
    assert found[0].subject.citation == CITATION


# -- known-good shapes -----------------------------------------------------------


def test_a_rule_that_reads_every_item_rule_joins_the_list():
    joiner = _rule(
        "widget_allowance_basis_met",
        ["Costs billed apart from rent on a regular basis"],
        "widget_costs_usable and widget_group_sized",
    )
    payload = _payload(ALLOWANCE_GATE, ALLOWANCE_SIZE_JUDGMENT, joiner)
    assert _forms(payload, ALLOWANCE_SOURCE) == []


def test_the_rule_that_cites_the_lead_in_and_reads_the_items_joins_the_list():
    joiner = _rule(
        "home_rule_met",
        ["Meeting the home rule includes all of the following:"],
        "state_resident and home_rule_met_on_arrival",
    )
    payload = _payload(HOME_RESIDENT, HOME_ARRIVAL, HOME_CONSUMER, joiner)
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


def test_a_gate_that_also_cites_text_after_the_last_item_is_not_a_gate():
    # The unmarked paragraph is not followed by the next letter, so it ends
    # the local run after item B; the gate's excerpt after it keeps it out.
    source = """
The sponsor's income is not counted for the following people:

A. People in the sponsor's group;

B. People sponsored by a body.

The rule for the next people lasts a year.

D. People who were harmed.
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


def test_a_count_item_is_a_factor_of_an_amount_not_a_split_condition():
    payload = _payload(ALLOWANCE_GATE, ALLOWANCE_SIZE_COUNT)
    assert _forms(payload, ALLOWANCE_SOURCE) == []


def test_a_constant_item_rule_is_not_an_item_rule():
    payload = _payload(HOME_RESIDENT, HOME_MINIMUM_STAY, HOME_CONSUMER)
    assert _forms(payload, HOME_SOURCE) == []


def test_item_rules_that_read_one_rule_citing_the_lead_in_paragraph_are_joined():
    shared = _rule(
        "only_part_month_payable",
        ["Only the first part month is payable in some requests."],
        "only_part_month",
    )
    duties = tuple(
        {
            **rule,
            "versions": [
                {"effective_from": "2026-01-01", "formula": "only_part_month_payable"}
            ],
        }
        for rule in CASES_DUTIES
    )
    assert _forms(_payload(shared, *duties), CASES_SOURCE) == []


def test_a_transitive_reader_of_every_item_rule_joins_the_list():
    middle = _rule(
        "widget_costs_and_size",
        ["Costs billed apart from rent on a regular basis"],
        "widget_costs_usable and widget_group_sized",
    )
    top = _rule(
        "widget_allowance_set",
        ["The group gets the full allowance when it pays a heating cost."],
        "widget_costs_and_size",
    )
    payload = _payload(ALLOWANCE_GATE, ALLOWANCE_SIZE_JUDGMENT, middle, top)
    assert _forms(payload, ALLOWANCE_SOURCE) == []


def test_another_lead_in_citer_that_reads_one_item_rule_leaves_the_others_loose():
    other = _rule(
        "allowance_selected",
        ["Groups billed apart get one of the following allowances:"],
        "full_allowance or billed_apart",
    )
    assert _forms(_payload(CHOICE_GATE, other, *CHOICE_ITEMS), CHOICE_SOURCE) == [
        "unread-gate"
    ]
    # A citer that reads every item rule joins them all.
    joiner = _rule(
        "allowance_selected",
        ["Groups billed apart get one of the following allowances:"],
        "full_allowance or part_allowance or phone_allowance",
    )
    assert _forms(_payload(CHOICE_GATE, joiner, *CHOICE_ITEMS), CHOICE_SOURCE) == []


def test_amount_items_on_another_entity_than_the_gate_are_not_loose():
    # A group amount may take a member gate's result as an aggregated input.
    gate = {**CHOICE_GATE, "entity": "Person"}
    amounts = [{**rule, "dtype": "Money"} for rule in CHOICE_ITEMS]
    assert _forms(_payload(gate, *amounts), CHOICE_SOURCE) == []
    # A condition item on another entity still needs a read path.
    assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == ["unread-gate"]
    # A date item on another entity still needs a read path.
    dates = [{**rule, "dtype": "Date"} for rule in CHOICE_ITEMS]
    assert _forms(_payload(gate, *dates), CHOICE_SOURCE) == ["unread-gate"]
    # An amount item on the gate's entity is loose.
    same = [{**amounts[0], "entity": "Person"}, *amounts[1:]]
    assert _forms(_payload(gate, *same), CHOICE_SOURCE) == ["unread-gate"]


def test_a_gate_that_encodes_items_inline_without_citing_them_is_refused():
    # A gate that encodes the items must cite them; one that cites only the
    # lead-in is unread and joined to nothing, however its formula nests.
    for formula in (
        "billed_apart and (pays_heating or pays_two_other_costs or pays_only_phone)",
        "not in_shared_house and not in_foster_care and billed",
        "billed and (not in_shared_house and not in_foster_care)",
        "billed and not (in_shared_house or in_foster_care)",
    ):
        gate = {
            **CHOICE_GATE,
            "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        }
        assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == [
            "unread-gate"
        ], formula


def test_a_declared_or_deferred_output_is_not_an_unread_gate():
    for key, entry in (
        ("outputs", "allowance_choice_applies"),
        (
            "deferred_outputs",
            {"output": f"{CITATION}#allowance_choice_applies", "reason": "x"},
        ),
    ):
        payload = _payload(CHOICE_GATE, *CHOICE_ITEMS)
        payload["module"][key] = [entry]
        assert _forms(payload, CHOICE_SOURCE) == [], key


def test_a_parameter_excerpt_only_joins():
    parameter = {
        **_rule(
            "heating_cost_minimum",
            ["Full allowance when a heating cost is paid"],
            "1",
            dtype="Count",
            kind="parameter",
        )
    }
    gate = {
        **CHOICE_GATE,
        "versions": [
            {"effective_from": "2026-01-01", "formula": "heating_cost_minimum > 0"}
        ],
    }
    # A gate that reads a parameter on one item is still a gate: the item
    # rules have no read path to it.
    assert _forms(_payload(gate, parameter, *CHOICE_ITEMS), CHOICE_SOURCE) == [
        "unread-gate"
    ]
    # Parameters that cite the items of a conjunctive list are not item rules.
    params = [
        _rule(f"p{index}", [excerpt], "1", kind="parameter")
        for index, excerpt in enumerate(
            ["Deny the part month", "Approve the later months"]
        )
    ]
    others = [_rule(f"other_{n}", [], "x") for n in range(2)]
    assert _forms(_payload(*params, *others), CASES_SOURCE) == []
    # The same citations by derived rules are a split.
    derived = [
        {
            **rule,
            "kind": "derived",
            "versions": [{"effective_from": "2026-01-01", "formula": "x"}],
        }
        for rule in params
    ]
    assert _forms(_payload(*derived, *others), CASES_SOURCE) == ["split"]


def test_a_gate_with_an_excerpt_that_is_not_located_is_not_a_gate():
    gate = _rule(
        "allowance_choice_applies",
        [
            "Groups billed apart get one of the following allowances:",
            "Text that the source does not print.",
        ],
        "billed_apart",
    )
    assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == []


def test_ellipsis_pieces_join_but_do_not_refuse():
    # Two rules that cite the items only through pieces between ellipses are
    # not item rules, so the split shape has no evidence.
    by_pieces = _payload(
        _rule("denied", ["Deny the part month ... send a notice."], "only_part_month"),
        _rule(
            "approved",
            ["Approve the later months ... the first month is not paid."],
            "later_ok",
        ),
    )
    assert _forms(by_pieces, CASES_SOURCE) == []
    # A joiner located only through pieces still joins the duties.
    joiner = _rule(
        "steps_applied",
        ["Deny the part month ... note that the first month is not paid."],
        "part_month_denied and later_months_approved",
    )
    two = (CASES_DUTIES[0], CASES_DUTIES[2])
    assert _forms(_payload(*two), CASES_SOURCE) == ["split"]
    assert _forms(_payload(*two, joiner), CASES_SOURCE) == []


def test_a_marked_lead_in_followed_by_its_own_next_sibling_has_no_items():
    source = """
(3) Keep the following records:

(4) Another duty.

(h) Report the following:

(i) A later duty.
"""
    assert read_source_lists(source.strip()) == ()


def test_a_bullet_lead_in_followed_by_the_same_bullet_has_no_items():
    # Layout does not show where a list under a bullet item would end.
    source = """
● A card with one of the following codes:

● Code one

● Code two
"""
    assert read_source_lists(source.strip()) == ()
    # Another bullet opens a list under it.
    source = """
● A card with one of the following codes:

○ Code one

○ Code two
"""
    (only,) = read_source_lists(source.strip())
    assert len(only.items) == 2


def test_an_item_with_one_reader_of_the_paragraph_rule_is_joined():
    # One of the two rules on the first item reads the paragraph rule; the
    # other does not. Each item still has a rule that reads it.
    shared = _rule(
        "only_part_month_payable",
        ["Only the first part month is payable in some requests."],
        "only_part_month",
    )
    reads_shared = [
        {
            **rule,
            "versions": [
                {"effective_from": "2026-01-01", "formula": "only_part_month_payable"}
            ],
        }
        for rule in CASES_DUTIES
    ]
    payload = _payload(shared, reads_shared[0], CASES_DUTIES[1], *reads_shared[2:])
    assert _forms(payload, CASES_SOURCE) == []
    # No rule on the second item reads it: refused.
    payload = _payload(shared, *reads_shared[:2], *CASES_DUTIES[2:])
    assert _forms(payload, CASES_SOURCE) == ["split"]


def test_loose_item_rules_that_read_a_rule_on_the_lead_in_paragraph_are_joined():
    source = """
Groups billed apart pay their own costs. Groups billed apart get one of the following allowances:

● Full allowance when a heating cost is paid

● Part allowance when two other costs are paid
"""
    shared = _rule(
        "billed_apart_group", ["Groups billed apart pay their own costs."], "apart"
    )
    items = [
        _rule(name, [excerpt], "billed_apart_group")
        for name, excerpt in (
            ("full_allowance", "Full allowance when a heating cost is paid"),
            ("part_allowance", "Part allowance when two other costs are paid"),
        )
    ]
    assert _forms(_payload(CHOICE_GATE, shared, *items), source) == []
    # Without the shared read the gate governs nothing.
    raw = [
        {**rule, "versions": [{"effective_from": "2026-01-01", "formula": "x"}]}
        for rule in items
    ]
    assert _forms(_payload(CHOICE_GATE, shared, *raw), source) == ["unread-gate"]


def test_parameters_that_cite_the_items_are_not_item_rules():
    parameters = [
        {**rule, "kind": "parameter", "dtype": "Judgment"} for rule in CHOICE_ITEMS
    ]
    other = _rule("other_rule", [], "billed_apart")
    assert _forms(_payload(CHOICE_GATE, other, *parameters), CHOICE_SOURCE) == []


def test_a_run_that_does_not_open_a_sequence_is_not_a_list():
    source = """
Report the following:

(c) A third duty.

(d) A fourth duty.
"""
    assert read_source_lists(source.strip()) == ()


def test_a_second_lead_in_citer_that_reads_no_item_rule_does_not_apply_it():
    # It reads only a parameter on an item and a constant item rule.
    parameter = _rule(
        "heating_cost_floor",
        ["Full allowance when a heating cost is paid"],
        "1",
        dtype="Count",
        kind="parameter",
    )
    constant = _rule(
        "phone_allowance_barred",
        ["Phone allowance when only a phone cost is paid"],
        "false",
    )
    other = _rule(
        "allowance_choice_known",
        ["Groups billed apart get one of the following allowances:"],
        "heating_cost_floor > 0 and not phone_allowance_barred",
    )
    payload = _payload(CHOICE_GATE, other, parameter, constant, *CHOICE_ITEMS[:2])
    assert _forms(payload, CHOICE_SOURCE) == ["unread-gate"]


def test_a_gate_that_is_not_a_judgment_is_not_a_gate():
    gate = {**CHOICE_GATE, "dtype": "Money"}
    assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == []


def test_a_rule_with_an_excerpt_printed_too_often_is_not_a_gate():
    # The repeated line lies before the lead-in, so the gate cites nothing
    # after it; the rule may cite any of the places, so it is not a gate.
    source = "Billed apart.\n\n" * 21 + CHOICE_SOURCE.strip()
    gate = _rule(
        "allowance_choice_applies",
        ["Billed apart.", "Groups billed apart get one of the following allowances:"],
        "billed_apart",
    )
    assert _forms(_payload(gate, *CHOICE_ITEMS), source) == []
    # Printed fewer times, it is read as a gate.
    source = "Billed apart.\n\n" * 2 + CHOICE_SOURCE.strip()
    assert _forms(_payload(gate, *CHOICE_ITEMS), source) == ["unread-gate"]


def test_a_leading_or_trailing_ellipsis_piece_only_joins():
    for excerpts in (
        ["... Deny the part month", "... Approve the later months"],
        ["Deny the part month ...", "Approve the later months …"],
    ):
        payload = _payload(
            _rule("denied", [excerpts[0]], "only_part_month"),
            _rule("approved", [excerpts[1]], "later_ok"),
        )
        assert _forms(payload, CASES_SOURCE) == [], excerpts


def test_a_gate_that_reads_one_item_rule_leaves_the_others_loose():
    gate = {
        **CHOICE_GATE,
        "versions": [
            {
                "effective_from": "2026-01-01",
                "formula": "billed_apart and full_allowance",
            }
        ],
    }
    assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == ["unread-gate"]


def test_a_gate_that_also_cites_one_item_leaves_the_others_loose():
    gate = _rule(
        "allowance_choice_applies",
        [
            "Groups billed apart get one of the following allowances:",
            "Full allowance when a heating cost is paid",
        ],
        "billed_apart",
    )
    assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == ["unread-gate"]
    # Proof citations alone do not apply the lead-in: an unread item rule on
    # the item that the gate cites stays loose.
    assert _forms(_payload(gate, CHOICE_ITEMS[0]), CHOICE_SOURCE) == ["unread-gate"]
    # A reader that cites nothing, or an output, does not join it to the
    # lead-in either: the reader drops the lead-in's condition.
    reader = _rule("allowance_paid", [], "full_allowance")
    assert _forms(_payload(gate, CHOICE_ITEMS[0], reader), CHOICE_SOURCE) == [
        "unread-gate"
    ]
    payload = _payload(gate, CHOICE_ITEMS[0])
    payload["module"]["outputs"] = ["full_allowance"]
    assert _forms(payload, CHOICE_SOURCE) == ["unread-gate"]


def test_a_gate_that_cites_every_item_beside_unread_item_rules_is_refused():
    # The gate cites the lead-in and all items, but its formula reads none of
    # the item rules, and nothing reads them.
    gate = _rule(
        "allowance_choice_applies",
        [
            "Groups billed apart get one of the following allowances:",
            "Full allowance when a heating cost is paid",
            "Part allowance when two other costs are paid",
            "Phone allowance when only a phone cost is paid",
        ],
        "billed_apart",
    )
    assert _forms(_payload(gate, *CHOICE_ITEMS), CHOICE_SOURCE) == ["unread-gate"]


def test_a_value_item_does_not_hide_a_split_of_conditions():
    # Two condition items split, beside a date rule and a text rule.
    payload = _payload(
        *CASES_DUTIES,
        _rule("later_month_start", ["Approve the later months"], "x", dtype="Date"),
        _rule("notice_text", ["send a notice."], "y", dtype="String"),
    )
    assert _forms(payload, CASES_SOURCE) == ["split"]
    # One condition rule alone is no split.
    payload = _payload(
        CASES_DUTIES[0],
        _rule("later_month_start", ["Approve the later months"], "x", dtype="Date"),
    )
    assert _forms(payload, CASES_SOURCE) == []


def test_condition_rules_on_one_item_are_no_split():
    payload = _payload(CASES_DUTIES[0], CASES_DUTIES[1])
    assert _forms(payload, CASES_SOURCE) == []


def test_same_glyph_bullets_after_a_colon_item_stay_siblings():
    source = """
A card shows one of the following codes:

● Code one

● Code two, unless the holder shows one of the following:

● A visa

● A passport
"""
    # Layout does not show where a list under the colon item would end, so
    # the same bullets stay siblings of the outer run.
    (first,) = read_source_lists(source.strip())
    assert len(first.items) == 4
    # A nested list of another marker kind stays inside its item.
    source = """
A card shows one of the following codes:

● Code one, with one of the following:

(1) Mark A

(2) Mark B

● Code two
"""
    outer = read_source_lists(source.strip())[0]
    assert len(outer.items) == 2


def test_an_enumerated_item_that_ends_with_a_colon_keeps_its_siblings():
    source = """
Use one of the following methods:

(1) The first method, when one of the following is appropriate:

(2) The second method.
"""
    lists = read_source_lists(source.strip())
    assert len(lists[0].items) == 2


def test_an_item_ends_at_a_section_heading_inside_its_text():
    source = (
        "1111.2222 Duties (XY) Duties include the following:\n\n"
        "1. give the papers; 2. sign the forms. 1111.2223.01 Next Part (XY) "
        "The next part says other things."
    )
    (only,) = read_source_lists(source)
    item = source[only.items[0][0] : only.items[0][1]]
    assert item.endswith("sign the forms.")
    # A rule that cites the next part does not cite the item.
    gate = _rule("duties_apply", ["Duties include the following:"], "x")
    next_part = _rule("next_part_rule", ["The next part says other things."], "y")
    assert _forms(_payload(gate, next_part), source) == []


def test_a_bullet_item_that_ends_with_another_colon_keeps_its_siblings():
    source = """
A card shows one of the following codes:

● Code one, as here:

● Code two
"""
    (only,) = read_source_lists(source.strip())
    assert len(only.items) == 2


def test_a_continuation_paragraph_belongs_to_the_item_before_it():
    source = """
The sponsor's income is not counted for the following people:

A. People in the sponsor's group;

B. People sponsored by a body.

The rule for the next people lasts a year.

C. People who were harmed.
"""
    (only,) = read_source_lists(source.strip())
    assert len(only.items) == 3
    assert source.strip()[only.items[1][0] : only.items[1][1]].endswith("a year.")
    # A gate that cites the lead-in and item C leaves items A and B loose.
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
    assert _forms(payload, source) == ["unread-gate"]


def test_a_paragraph_that_is_a_lead_in_is_no_continuation():
    source = """
Use the following steps:

1. Ask.

2. Check.

Then use the following steps:

3. Decide.
"""
    first = read_source_lists(source.strip())[0]
    assert len(first.items) == 2


def test_a_gate_with_a_loose_item_before_a_colon_bullet_item_is_refused():
    source = """
Proof of status includes one of the following:

● A green form

● A blue form with one of the following codes:

● Code one

● Code two

● A red form
"""
    gate = _rule(
        "status_proof_listed",
        ["Proof of status includes one of the following:", "A red form"],
        "has_red_form",
    )
    loose = _rule("green_form_proof", ["A green form"], "has_green_form")
    assert _forms(_payload(gate, loose), source) == ["unread-gate"]


def test_a_skipped_letter_gets_no_continuation():
    source = """
Count the following people:

A. People in the group;

B. People sponsored by a body.

The rule lasts a year.

D. People who were harmed.
"""
    (only,) = read_source_lists(source.strip())
    assert len(only.items) == 2
