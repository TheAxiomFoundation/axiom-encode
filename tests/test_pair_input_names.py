"""True names of the switched fact that the pair check missed (#2968, #2944)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from axiom_encode.harness import pair_input_names as names
from axiom_encode.harness import source_completeness as sc
from tests.pair_cases import pair_finding


def _finding(law, output, formula, name, **where):
    cases = [
        ("2021", {"applied": True, name: v}, {output: v != formula.startswith("not ")})
        for v in (False, True)
    ]
    return pair_finding(law, {output: f"applied and {formula}"}, cases, **where)


@pytest.mark.parametrize(
    ("condition", "formula", "right"),
    [
        ("a beneficiary", "not is_beneficiary_under_regulation_57", True),
        # Reversed, another fact, one shared word, or no defining place.
        ("a beneficiary", "is_beneficiary_under_regulation_57", False),
        ("a beneficiary", "not is_insured_under_regulation_57", False),
        ("a covered worker", "not is_foreign_worker_under_regulation_57", False),
    ],
)
def test_a_name_may_end_in_the_place_that_defines_its_term(condition, formula, right):
    law = f"A person is entitled to a supplement unless the person is {condition}."
    name = formula.removeprefix("not ")
    assert (_finding(law, "entitled", formula, name) is None) is right


def test_a_place_that_the_text_contradicts_stays_in_the_name():
    short = names._name_without_defining_place
    name = "is_beneficiary_under_regulation_57"
    unless = "unless the person is a beneficiary"
    for place in (
        "under section 12",
        "under reg 58",
        "under s 57",
        "under article 4",
        "under the Act",
        "as defined in the Order",
        "under these Rules",
        "within the meaning of Division C",
        "as described in item IV",
    ):
        assert short(name, f"{unless} {place}", "") is None
    # The law's own numbers for regulations.
    assert short(name, unless, "Regulation 58 defines a beneficiary.") is None
    assert short(name, unless, "Regulation 57 defines a beneficiary.")
    assert short(name, "unless the partner is an active beneficiary", "")


JOINED = "two_or_more_entitlement_periods_form_one_continuous_period"
IF_JOINED = (
    "If 2 or more entitlement periods form 1 continuous period, the days are 90."
)
VETERAN = "person_is_veteran"


@pytest.mark.parametrize(
    ("first", "second", "formula", "right"),
    [
        (IF_JOINED, "allowed", f"not {JOINED}", True),
        (IF_JOINED, "allowed", JOINED, False),
        (IF_JOINED, "allowed", f"not {VETERAN}", False),
        # The exception of (1) isn't its condition, and "refused" shows no direction.
        ("The days are 90 unless the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("This ceases to apply if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("The days are 90 even if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        # A condition of another sentence, of a part, or beside another condition.
        ("Where the person is insured, it is 90. If the person is a veteran, tell the insurer.", "allowed", f"not {VETERAN}", False),
        ("The days are 90. If the person is a veteran, this paragraph is suspended.", "allowed", f"not {VETERAN}", False),
        ("Illness counts, and, if the person is a veteran, counts double.", "allowed", f"not {VETERAN}", False),
        ("Where the person is insured, it is 90, if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("If the person is a worker without a break, the days are 90.", "allowed", "not person_is_worker", False),
        ("If the person is a veteran, it is 90, when the person is a worker.", "allowed", f"not {VETERAN}", False),
        ("The rate is 90, or 120 a week, if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("The days are 90, increased to 120, if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("The days are 90 for an illness, if the person is a veteran.", "allowed", f"not {VETERAN}", True),
        ("The days are 90. The insurer is told, if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        # Paragraph (1) also gives something to everyone else.
        ("If the person is a veteran, the days are 120, and for any person, 90.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 120, and are 90 for all persons.", "allowed", f"not {VETERAN}", False),
        # Paragraph (1) gives everyone else nothing, or its words don't show it.
        ("If the person is a veteran, the days are 120 for the veteran, and are 90 for all persons living with the veteran.", "allowed", f"not {VETERAN}", True),
        ("If the person is a veteran, the hours are 48 for a manager, and for any person, 40 in a week of harvest.", "allowed", f"not {VETERAN}", True),
        ("If the person is a veteran, the 90 days are doubled.", "allowed", f"not {VETERAN}", True),
        ("If the person is a veteran, the days are 120, otherwise 90.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 120, or else 90.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 120, and 90 for everyone else.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 120, instead of 90.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 120 rather than 90.", "allowed", f"not {VETERAN}", False),
        ("The rate is 90 or 120 a week, if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("The days are 90 and increase to 120, if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("The days are 90, if the person is a veteran.", "allowed", f"not {VETERAN}", True),
        ("If the person is a veteran, the days are 90.", "allowed", f"not {VETERAN}", True),
        # The only comma stands elsewhere.
        ("For an illness, the days are 90 if the person is a veteran.", "allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 90.", "no claim is allowed", f"not {VETERAN}", False),
        ("If the person is a veteran, the days are 90.", "refused", VETERAN, False),
    ],
)  # fmt: skip
def test_a_name_may_state_the_condition_of_the_cited_paragraph(
    first, second, formula, right
):
    claim = second if " " in second else f"the claim is {second}"
    law = (
        f"The days are counted as follows:\n(1) {first}\n(2) For a period to which "
        f"paragraph (1) does not apply, {claim}.\n"
        "(3) If the person is a veteran, the insurer is notified."
    )
    name = formula.removeprefix("not ")
    finding = _finding(law, "result", formula, name, where="7 U.S.C. 9999(a)(2)")
    assert ("`(2)" not in finding) is right


DISPUTE = (
    "Benefits shall not be paid for unemployment caused by a labor dispute. This "
    "section shall not apply if "
)
NEITHER = "individual_neither_participates_finances_nor_is_directly_interested"
PLAIN = "individual_participates_finances_or_is_directly_interested"


@pytest.mark.parametrize(
    ("formula", "right"),
    [(f"not {NEITHER}", True), (NEITHER, False), (PLAIN, True), (f"not {PLAIN}", False)],
)  # fmt: skip
def test_neither_nor_in_a_name_is_a_negation(formula, right):
    law = (
        f"{DISPUTE}the individual is not participating in, financing or directly "
        "interested in the dispute."
    )
    name = formula.removeprefix("not ")
    assert (_finding(law, "bar_applies", formula, name) is None) is right


def test_one_not_is_no_neither_for_a_second_clause():
    active = sc._source_exception_selector_active_value
    name = "neither_registered_nor_resident"
    assert active("if the person is not registered or resident", name)
    assert active("if the person is neither registered nor resident", name)
    assert not active("if the person is not registered or is a resident", name)
    assert not active("if the person is not registered or lives as a resident", name)
    for joined in ("and insured or resident", "but insured or resident"):
        assert not active(f"if the person is not registered {joined}", name)


REFUSED = "employer_refused_to_conform_to_agreement"
HELPER = "nonconformity_precludes_labor_dispute_disqualification"


@pytest.mark.parametrize(
    ("fact", "bar", "right"),
    [
        (REFUSED, f"not {HELPER}", True),
        (REFUSED, HELPER, False),
        ("employer_is_insured", f"not {HELPER}", False),
        # One telling word isn't enough behind a helper.
        ("is_refused", f"not {HELPER}", False),
        ("agreement", f"not {HELPER}", False),
        ("employer_is_new", f"not {HELPER}", False),
    ],
)
def test_a_helper_rule_carries_the_exception_of_its_input(fact, bar, right):
    law = f"{DISPUTE}the employer refused to conform to the agreement."
    rules = {HELPER: fact, "bar_applies": f"dispute and {bar}"}
    cases = [
        ("2021", {"dispute": True, fact: v}, {HELPER: v, "bar_applies": v == (bar == HELPER)})
        for v in (False, True)
    ]  # fmt: skip
    assert (pair_finding(law, rules, cases) is None) is right


@pytest.mark.parametrize(
    ("provision", "fact", "helper", "output", "negate"),
    [
        (
            "A person is entitled to a supplement unless ",
            "claim_made",
            "person_is_entitled",
            "refusal_notice_due",
            True,
        ),
        (DISPUTE, "dispute", "labor_dispute_bar_stands", "benefits_payable", True),
        (
            DISPUTE,
            "dispute",
            "labor_dispute_bar_stands",
            "claimant_is_disqualified",
            False,
        ),
        (
            "A person is not eligible for benefits if ",
            "claim_made",
            "claim_may_proceed",
            "bar_applies",
            True,
        ),
    ],
)
def test_another_rule_reading_a_helper_preserves_its_pair(
    provision, fact, helper, output, negate
):
    law = f"{provision}the employer refused to conform to the agreement."
    rules = {
        helper: f"not {REFUSED}",
        output: f"{fact} and {'not ' if negate else ''}{helper}",
    }
    cases = [
        (
            "2021",
            {fact: True, REFUSED: refused},
            {helper: not refused, output: refused if negate else not refused},
        )
        for refused in (False, True)
    ]
    assert pair_finding(law, rules, cases) is None
    assert pair_finding(law, rules, cases[:1]) is not None


def _behind(helper, held, facts=({REFUSED: False}, {REFUSED: True}), active=True):
    """The input behind a helper with the values ``held`` in two cases."""

    cases = [
        {"input": given, "output": {"helper": "holds" if value else "not_holds"}}
        for given, value in zip(facts, held, strict=True)
    ]
    witness = SimpleNamespace(
        selector_name="helper", active_value=active, case_pair_identity=(0, 1)
    )
    rules = {"helper": {"name": "helper", "versions": [{"formula": helper}]}}
    return names._switched_input(witness, dict(enumerate(cases)), rules)


def test_the_value_of_the_input_counts_and_not_the_helpers():
    assert _behind(REFUSED, (False, True)) == (REFUSED, True)
    assert _behind(f"not {REFUSED}", (True, False)) == (REFUSED, False)
    # A helper with one value, two changed inputs, and an input it doesn't read.
    assert _behind(REFUSED, (True, True)) is None
    two = ({REFUSED: False, "other": False}, {REFUSED: True, "other": True})
    assert _behind(f"{REFUSED} or other", (False, True), two) is None
    assert _behind("other", (False, True)) is None


@pytest.mark.parametrize(
    ("helper", "right"), [(REFUSED, True), (f"not {REFUSED}", False)]
)
def test_a_helper_that_turns_the_fact_round_shows_the_reverse(helper, right):
    """The bar falls away with the helper, whatever the helper's value says."""

    held = [value == right for value in (False, True)]
    cases = [
        {"input": {REFUSED: value}, "output": {"helper": "holds" if h else "not_holds"}}
        for value, h in zip((False, True), held, strict=True)
    ]
    witness = sc._ExceptionWitness(
        "bar",
        "helper",
        active_value=True,
        blocks=True,
        boolean_effect=True,
        zeroes=False,
        numeric_transition=None,
        case_pair_identity=tuple(id(case) for case in cases),
    )
    shown = names.named_witnesses(
        {witness},
        SimpleNamespace(text="", path=()),
        condition_text="if the employer refused to conform to the agreement.",
        numeric_interval=None,
        requirement="exclude",
        source_text="",
        corpus_citation_path="",
        principal_rules={
            "bar": {"name": "bar", "versions": [{"formula": "not helper"}]},
            "helper": {"name": "helper", "versions": [{"formula": helper}]},
        },
        asserted_by_rule={"bar": cases},
    )
    # Marked as a pair that may add a match and never displace one.
    assert [pair.one_version for pair in shown] == ([True] if right else [])


BENEFICIARY = "is_beneficiary_under_regulation_57"
ENTITLEMENT = "A person is entitled to the supplement if the person is a resident"
UNLESS = "unless the person is a beneficiary"
LAW = f"{ENTITLEMENT}, {UNLESS}."


@pytest.mark.parametrize(
    ("law", "term", "accepted"),
    [
        (LAW, BENEFICIARY, False),
        # The existing direction check also refuses the correct rule here.
        (LAW, f"not {BENEFICIARY}", False),
        (LAW, "is_beneficiary", False),
        *[
            (
                f"A person {verb} if the person is a resident, {UNLESS}.",
                f"not {BENEFICIARY}",
                True,
            )
            for verb in ("is payable", "qualifies", "shall be paid", "may claim")
        ],
    ],
)
def test_exception_after_a_requirement(law, term, accepted):
    name = term.removeprefix("not ")
    output = "entitled_to_supplement"
    cases = [
        (
            "2021",
            {"is_resident": resident, name: beneficiary},
            {output: resident and (beneficiary != term.startswith("not "))},
        )
        for resident in (False, True)
        for beneficiary in (False, True)
    ]
    assert (
        pair_finding(law, {output: f"is_resident and {term}"}, cases) is None
    ) is accepted


@pytest.mark.parametrize("table", [False, True])
@pytest.mark.parametrize("pointer_first", [False, True])
def test_a_pointer_cannot_take_the_licence_pair(table, pointer_first):
    pointer = "This section is subject to clause 7 (Medical review) of Schedule 4."
    valid = "The licence is valid unless the holder is unfit."
    first = f"(1) {pointer} {valid}" if pointer_first else f"(1) {valid} {pointer}"
    second = "(2) A holder is unfit if the holder has a medical review."
    rules = {
        "holder_is_unfit": [("2020-01-01", "has_medical_review", second)],
        "licence_is_valid": [
            ("2020-01-01", "licence_was_issued and not holder_is_unfit", first)
        ],
    }
    cases = [
        (
            "2021",
            {"licence_was_issued": True, "has_medical_review": review},
            {"holder_is_unfit": review, "licence_is_valid": not review},
        )
        for review in (False, True)
    ]
    assert (
        pair_finding(
            f"{first}\n{second}",
            rules,
            cases,
            table=table,
            citation="nz/statute/act/public/2025/0101/section/17",
        )
        is None
    )


@pytest.mark.parametrize(
    "ending",
    ["lived abroad", "had lived abroad", "can work", "insured or lives abroad"],
)
def test_one_not_does_not_cover_an_independent_verb(ending):
    name = "neither_registered_nor_" + ending.replace(" ", "_")
    assert not sc._source_exception_selector_active_value(
        f"if the person is not registered or {ending}", name
    )


def _named_pair(
    name, clause, condition, *, path=(), law="", transition=None, interval=None
):
    witness = sc._ExceptionWitness(
        "result",
        name,
        active_value=not path,
        blocks=not path,
        boolean_effect=True,
        zeroes=False,
        numeric_transition=transition,
    )
    return names.named_witnesses(
        {witness},
        SimpleNamespace(text=clause, path=path),
        condition_text=condition,
        numeric_interval=interval,
        requirement="enable" if path else "exclude",
        source_text=law,
        corpus_citation_path="us/statute/7/9999/a",
        principal_rules={
            "result": {"name": "result", "versions": [{"formula": f"not {name}"}]}
        },
        asserted_by_rule={},
    )


def test_a_short_name_cannot_replace_numeric_evidence():
    condition = "unless the income is at least 18"
    name = "income_under_regulation_57"
    interval = sc._NumericInterval(
        SimpleNamespace(end=len(condition)), True, None, False
    )
    assert _named_pair(name, "", condition)
    assert not _named_pair(name, "", condition, transition=(17, 18))
    assert not _named_pair(name, "", condition, interval=interval)


def test_a_short_name_cannot_state_an_age():
    [witness] = _named_pair(BENEFICIARY, "", UNLESS)
    shown = [
        names.named_witnesses(
            {replace(witness, calendar_attainment_age=age)},
            SimpleNamespace(text="", path=()),
            condition_text=UNLESS,
            numeric_interval=None,
            requirement="exclude",
            source_text="",
            corpus_citation_path="",
            principal_rules={"result": {"name": "result"}},
            asserted_by_rule={},
        )
        for age in (None, 65)
    ]
    assert [len(pairs) for pairs in shown] == [1, 0]


def test_a_cited_label_that_stands_twice_lends_no_condition(monkeypatch):
    clause = "For a period to which paragraph (1) does not apply, the claim is allowed."
    parts = [
        SimpleNamespace(path=("a", "1"), text=f"(1) If the person is {who}, it is 90.")
        for who in ("a veteran", "insured")
    ]
    for structure, found in ((parts[:1], 1), (parts, 0)):
        monkeypatch.setattr(
            names.sc, "recognize_source_structure", lambda *_, s=structure, **__: s
        )
        pairs = _named_pair(VETERAN, clause, "does not apply", path=("a", "2"))
        assert len(pairs) == found


@pytest.mark.parametrize("word", ["if", "when"])
@pytest.mark.parametrize(
    "lead",
    [
        "The supplement is payable to a resident",
        "A resident may receive the supplement",
        "A person who is a resident is eligible",
        "A resident is exempt",
        "A resident qualifies for the supplement",
        "The supplement shall be paid to a resident",
        "A resident may claim the supplement",
    ],
)
def test_but_not_if_cannot_let_a_reversed_rule_through(lead, word):
    law = f"{lead}, but not {word} the person is a beneficiary."
    cases = [
        ("2021", {"is_resident": r, BENEFICIARY: b}, {"supplement_payable": r and b})
        for r in (False, True)
        for b in (False, True)
    ]
    rules = {"supplement_payable": f"is_resident and {BENEFICIARY}"}
    assert pair_finding(law, rules, cases)


@pytest.mark.parametrize("word", ["if", "when", "where"])
def test_a_clause_with_but_not_if_gets_no_new_match(word):
    ending = f"{word} the person is a beneficiary."
    assert _named_pair(BENEFICIARY, f"A resident is exempt, except {ending}", UNLESS)
    assert not _named_pair(
        BENEFICIARY, f"A resident is exempt, but not {ending}", UNLESS
    )


def test_only_the_citing_condition_can_borrow_the_sibling_condition():
    clause = "For a period to which paragraph (1) does not apply, the claim is allowed."
    law = f"""(a) First group:
(1) If the person is insured, the days are 60.
(2) {clause}
(b) Second group:
(1) If the person is a veteran, the days are 90.
(2) {clause}"""

    def shown(path, condition="does not apply"):
        return _named_pair(VETERAN, clause, condition, path=path, law=law)

    assert shown(("b", "2"))
    assert not shown(("a", "2"))
    assert not shown(("b", "2"), "if the person is insured")


@pytest.mark.parametrize(
    "effect", ["is eligible for benefits if", "is entitled to benefits when"]
)
def test_a_student_cannot_be_required(effect):
    law = f"An individual {effect} the individual is unemployed, unless the individual is a student."
    student = "is_student_under_regulation_57"
    cases = [
        ("2021", {"is_unemployed": u, student: s}, {"benefits": u and s})
        for u in (False, True)
        for s in (False, True)
    ]
    assert pair_finding(law, {"benefits": f"is_unemployed and {student}"}, cases)


@pytest.mark.parametrize(
    "law",
    [
        f"{ENTITLEMENT}, except if the person is a beneficiary.",
        f"Unless the person is a beneficiary, {ENTITLEMENT.lower()}.",
    ],
)
def test_switching_only_the_exception_cannot_prove_a_reversed_rule(law):
    cases = [
        ("2021", {"is_resident": True, BENEFICIARY: v}, {"entitled_to_supplement": v})
        for v in (False, True)
    ]
    assert pair_finding(
        law, {"entitled_to_supplement": f"is_resident and {BENEFICIARY}"}, cases
    )


def test_another_output_cannot_rescue_a_reversed_rule():
    law = f"Unless the person is a beneficiary, {ENTITLEMENT.lower()}."
    rules = {
        "entitled_to_supplement": "is_resident and is_beneficiary",
        "notice_needed": f"applied and {BENEFICIARY}",
    }
    cases = [
        (
            "2021",
            {
                "is_resident": True,
                "is_beneficiary": plain,
                "applied": True,
                BENEFICIARY: qualified,
            },
            {"entitled_to_supplement": plain, "notice_needed": qualified},
        )
        for plain in (False, True)
        for qualified in (False, True)
    ]
    assert pair_finding(law, rules, cases)
