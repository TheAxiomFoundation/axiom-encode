"""Pairs of cases for one sentence whose condition is a duty and its breach.

The laws, the modules and the cases are made up, but for one sentence of title 26.
"""

from __future__ import annotations

import functools
import itertools
import re

import pytest
import yaml

from axiom_encode.harness import case_opening
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.case_opening import read_sentence, sentence_pairs

CITATION = "us/statute/99/9997"
LOCAL = "us:statutes/99/9997"
SOURCE = (
    "(vi) Special rule In the case of a member who is required by the Board to provide "
    "information to the Board to determine the applicable monthly payment of the member "
    "under this subparagraph, and who does not comply with such requirement, the "
    "applicable monthly payment of the member shall be— (I) the sum of the monthly "
    "payment amounts the member would have paid for each of the member’s advances made "
    "under this part under a standard repayment plan with a fixed monthly repayment "
    "amount, paid over a period of 5 years, based on the outstanding principal due on "
    "such advance when such advance entered repayment; and (II) determined pursuant to "
    "this clause until the date on which the member provides such information to the "
    "Board."
)
# The same rule in plain words, which the check has always read.
PLAIN = (
    "(vi) Special rule If a member is required by the Board to provide information to "
    "the Board to determine the applicable monthly payment of the member under this "
    "subparagraph, and does not provide such information, the applicable monthly payment "
    "of the member shall be the standard monthly payment."
)
OUTPUT = "applicable_monthly_payment"
REQUIRED = "board_requires_information"
PROVIDED = "member_has_provided_information"
ENTERED = "advance_entered_repayment"
FACTS = (REQUIRED, PROVIDED, ENTERED)
STANDARD, ORDINARY = "standard_monthly_payment", "ordinary_payment"
CONDITION = f"{REQUIRED} and not {PROVIDED}"
RIGHT = f"if {CONDITION}: {STANDARD}\nelse: {ORDINARY}"
HELPER = "noncompliance_applies"
BY_HELPER = f"if {HELPER}: {STANDARD}\nelse: {ORDINARY}"
MONEY = {"entity": "Person", "dtype": "Money", "unit": "USD", "period": "Year"}
FACT = {"entity": "Person", "dtype": "Boolean", "period": "Year"}
JUDGMENT = {"entity": "Person", "dtype": "Judgment", "period": "Year"}


def breached(required, provided, third):
    return required and not provided


def analyze(module, cases, source):
    profile = vp._numeric_profile_for_citation_path(CITATION)
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [
        issue
        for issue in analysis.issues
        if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


def findings(
    formula=RIGHT,
    pays=breached,
    source=SOURCE,
    *,
    helpers=(),
    facts=FACTS,
    output=OUTPUT,
    versions=(),
    keep=lambda *row: True,
    asserts=lambda *row: True,
    amounts=(STANDARD, ORDINARY),
    worth=(90, 40),
):
    """The exception-pair findings.

    ``pays`` works out for three facts whether the module gives the first amount, or how
    much it gives, and ``helpers`` adds rules, each with its formula and its own result.
    """

    def rule(name, text, kind):
        return {
            "name": name,
            "kind": "derived",
            **kind,
            "source": f"{CITATION}/vi",
            "versions": [{"effective_from": "2020-01-01", "formula": text}],
        }

    rules = [rule(output, formula, MONEY)]
    rules[0]["versions"] += versions
    rules += [rule(name, text, kind) for name, text, kind, _result in helpers]
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITATION}},
        "inputs": [
            *({"name": name, **FACT} for name in facts),
            *({"name": name, **MONEY} for name in amounts),
        ],
        "rules": rules,
    }
    cases = []
    for row in itertools.product((False, True), repeat=3):
        if not keep(*row):
            continue
        given = {**dict(zip(facts, row, strict=True)), **dict(zip(amounts, worth))}
        results = {name: result(*row) for name, _text, _kind, result in helpers}
        if asserts(*row):
            paid = pays(*row)
            results[output] = worth[not paid] if isinstance(paid, bool) else paid
        cases.append(
            {
                "name": f"case {row}",
                "period": "2026",
                "input": {f"{LOCAL}#input.{k}": v for k, v in given.items()},
                "output": {f"{LOCAL}#{k}": v for k, v in results.items()},
            }
        )
    return analyze(module, cases, source)


def judged(name, text, result):
    return (
        name,
        text,
        JUDGMENT,
        lambda *row: "holds" if result(*row) else "not_holds",
    )


def amount(name, text, result):
    return (name, text, MONEY, result)


def with_facts(duty, act):
    """The right rule with two other names for its facts."""

    return {
        "formula": f"if {duty} and not {act}: {STANDARD}\nelse: {ORDINARY}",
        "facts": (duty, act, ENTERED),
    }


APPLIES = judged(HELPER, CONDITION, breached)
LEASED = (REQUIRED, PROVIDED, "farm_is_leased")

RIGHT_RULES = {
    "in one formula": {},
    "behind a helper": {"formula": BY_HELPER, "helpers": [APPLIES]},
    "behind two helpers": {
        "formula": BY_HELPER,
        "helpers": [
            judged(HELPER, "duty_exists and not duty_done", breached),
            judged("duty_exists", REQUIRED, lambda *row: row[0]),
            judged("duty_done", PROVIDED, lambda *row: row[1]),
        ],
    },
    "the other way round": {
        "formula": f"if not {REQUIRED} or {PROVIDED}: {ORDINARY}\nelse: {STANDARD}"
    },
    "an ordinary payment with a condition of its own": {
        "formula": f"if {CONDITION}: {STANDARD}\nelse: payment_after_limit",
        "pays": lambda required, provided, leased: (
            90 if required and not provided else 40 * (not leased)
        ),
        "facts": LEASED,
        "helpers": [
            amount(
                "payment_after_limit",
                f"if farm_is_leased: 0\nelse: {ORDINARY}",
                lambda required, provided, leased: 40 * (not leased),
            )
        ],
    },
    "the longest names": {
        **with_facts(
            "member_is_required_to_provide_payment_determination_information_to_board",
            "member_has_provided_required_payment_determination_information_to_board",
        )
    },
    "the authority requires it from the member": with_facts(
        "board_requires_payment_determination_information_from_member", PROVIDED
    ),
}

OPPOSITE = {"pays": lambda *row: not breached(*row)}
XOR = f"({CONDITION}) or (not {REQUIRED} and {PROVIDED})"
WRONG_RULES = {
    "turned round": {
        "formula": f"if {CONDITION}: {ORDINARY}\nelse: {STANDARD}",
        **OPPOSITE,
    },
    "turned round after a right helper": {
        "formula": f"if {HELPER}: {ORDINARY}\nelse: {STANDARD}",
        "helpers": [APPLIES],
        **OPPOSITE,
    },
    "turned round in a match": {
        "formula": f"match {HELPER}:\n  false => {STANDARD}\n  true => {ORDINARY}",
        "helpers": [APPLIES],
        **OPPOSITE,
    },
    "turned round in a later version": {
        "formula": BY_HELPER,
        "helpers": [APPLIES],
        "versions": [
            {
                "effective_from": "2030-01-01",
                "formula": f"if {HELPER}: {ORDINARY}\nelse: {STANDARD}",
            }
        ],
    },
    "for everybody": {"formula": STANDARD, "pays": lambda *row: True},
    "only the duty": {
        "formula": f"if {REQUIRED}: {STANDARD}\nelse: {ORDINARY}",
        "pays": lambda required, provided, third: required,
    },
    "only the breach": {
        "formula": f"if not {PROVIDED}: {STANDARD}\nelse: {ORDINARY}",
        "pays": lambda required, provided, third: not provided,
    },
    "one part is enough": {
        "formula": f"if {REQUIRED} or not {PROVIDED}: {STANDARD}\nelse: {ORDINARY}",
        "pays": lambda required, provided, third: required or not provided,
    },
    "a duty that is done": {
        "formula": f"if {REQUIRED} and {PROVIDED}: {STANDARD}\nelse: {ORDINARY}",
        "pays": lambda required, provided, third: required and provided,
    },
    "no duty": {
        "formula": f"if not {REQUIRED} and not {PROVIDED}: {STANDARD}\n"
        f"else: {ORDINARY}",
        "pays": lambda required, provided, third: not required and not provided,
    },
    "also what nobody asked for": {
        "formula": f"if not ({XOR}): {ORDINARY}\nelse: {STANDARD}",
        "pays": lambda required, provided, third: required != provided,
    },
    "also what nobody asked for, in another form": {
        "formula": f"if {CONDITION} or (not {REQUIRED} and {PROVIDED} == true): "
        f"{STANDARD}\nelse: {ORDINARY}",
        "pays": lambda required, provided, third: required != provided,
    },
    # The formula never gives the standard payment, whatever its cases say.
    "a third fact in a condition that always holds": {
        "formula": f"if {HELPER} or not {HELPER} or farm_is_leased: {ORDINARY}\n"
        f"else: {STANDARD}",
        "facts": LEASED,
        "helpers": [APPLIES],
    },
    "a third fact that decides nothing": {
        "formula": f"if {HELPER} and (farm_is_leased or not farm_is_leased): "
        f"{STANDARD}\nelse: {ORDINARY}",
        "facts": LEASED,
        "helpers": [APPLIES],
    },
    "a condition that leads back to itself": {
        "formula": BY_HELPER,
        "helpers": [judged(HELPER, f"{CONDITION} or {HELPER}", breached)],
    },
    "a condition that leads back to itself through another": {
        "formula": BY_HELPER,
        "helpers": [
            judged(HELPER, f"{CONDITION} and duty_exists", breached),
            judged("duty_exists", f"{REQUIRED} or {HELPER}", lambda *row: row[0]),
        ],
    },
    "a stated result that leads back to itself": {
        "formula": f"if {HELPER}: standard_plan_payment\nelse: {ORDINARY}",
        "helpers": [
            APPLIES,
            amount("standard_plan_payment", "standard_plan_payment", lambda *row: 90),
        ],
    },
    "another result that leads back to itself": {
        "formula": f"if {HELPER}: {STANDARD}\nelse: other_charge",
        "helpers": [APPLIES, amount("other_charge", "other_charge", lambda *row: 40)],
    },
    "two duties": {
        "formula": f"if {REQUIRED} and member_is_required_to_provide_information: "
        f"{STANDARD}\nelse: {ORDINARY}",
        "pays": lambda required, also_required, third: required and also_required,
        "facts": (REQUIRED, "member_is_required_to_provide_information", ENTERED),
    },
    "one more fact": {
        "formula": f"if {CONDITION} and farm_is_leased: {STANDARD}\nelse: {ORDINARY}",
        "pays": lambda *row: breached(*row) and row[2],
        "facts": LEASED,
    },
    "one more fact in the result": {
        "formula": f"if {CONDITION}: (if farm_is_leased: {STANDARD} else: "
        f"{ORDINARY})\nelse: {ORDINARY}",
        "pays": lambda *row: breached(*row) and row[2],
        "facts": LEASED,
    },
    "one more fact behind the result": {
        "formula": f"if {CONDITION}: standard_plan_payment\nelse: {ORDINARY}",
        "pays": lambda *row: breached(*row) and row[2],
        "facts": LEASED,
        "helpers": [
            amount(
                "standard_plan_payment",
                "payment_kept",
                lambda required, provided, leased: 90 if leased else 30,
            ),
            amount(
                "payment_kept",
                f"if farm_is_leased: {STANDARD}\nelse: 30",
                lambda required, provided, leased: 90 if leased else 30,
            ),
        ],
    },
    # The other result gives the standard payment to somebody without the duty.
    "the result behind the other result": {
        "formula": f"if {CONDITION}: {STANDARD}\nelse: other_charge",
        "pays": lambda required, provided, third: required != provided,
        "helpers": [
            amount(
                "other_charge",
                f"if not {REQUIRED} and {PROVIDED}: {STANDARD}\nelse: {ORDINARY}",
                lambda required, provided, third: (
                    90 if provided and not required else 40
                ),
            )
        ],
    },
    "a second standard payment behind the other result": {
        "formula": f"if {CONDITION}: {STANDARD}\nelse: other_charge",
        "pays": lambda required, provided, third: required != provided,
        "amounts": (STANDARD, ORDINARY, "standard_payment"),
        "worth": (90, 40, 90),
        "helpers": [
            amount(
                "other_charge",
                f"if not {REQUIRED} and {PROVIDED}: standard_payment\nelse: {ORDINARY}",
                lambda required, provided, third: (
                    90 if provided and not required else 40
                ),
            )
        ],
    },
    "what the result rests on behind the other result": {
        "formula": f"if {CONDITION}: standard_plan_payment\nelse: other_charge",
        "pays": lambda required, provided, third: required != provided,
        "amounts": ("base_charge", ORDINARY),
        "helpers": [
            amount("standard_plan_payment", "base_charge", lambda *row: 90),
            amount(
                "other_charge",
                f"if not {REQUIRED} and {PROVIDED}: base_charge\nelse: {ORDINARY}",
                lambda required, provided, third: (
                    90 if provided and not required else 40
                ),
            ),
        ],
    },
    "the result of each advance as the other result": {
        "formula": f"if {HELPER}: {STANDARD}\nelse: sum(advances.{STANDARD})",
        "helpers": [APPLIES],
    },
    "both payments": {
        "formula": f"if {CONDITION}: {STANDARD} + {ORDINARY}\nelse: {ORDINARY}",
        "pays": lambda *row: 130 if breached(*row) else 40,
    },
    "something added to both results": {
        "formula": f"(if {CONDITION}: {STANDARD} else: {ORDINARY}) + 0",
    },
    "another output": {"output": "applicable_monthly_payment_on_paper"},
    # Names of the result.
    **{
        f"the result is {name}": {
            "amounts": (name, ORDINARY),
            "formula": f"if {CONDITION}: {name}\nelse: {ORDINARY}",
        }
        for name in (
            "non_standard_monthly_payment",
            "nonstandard_monthly_payment",
            "not_standard_monthly_payment",
            "unstandard_monthly_payment",
            "payment_without_standard_plan",
            "no_standard_payment",
            "monthly_payment",
        )
    },
    # Names of the facts: another person, another thing, another act.
    **{
        f"{duty} and not {act}": with_facts(duty, act)
        for duty, act in (
            (REQUIRED, "board_has_provided_information"),
            (REQUIRED, "member_has_provided_payment"),
            (REQUIRED, "member_has_information"),
            (REQUIRED, "member_is_required_to_provide_information"),
            (REQUIRED, "information_has_been_provided"),
            (REQUIRED, "member_has_not_provided_information"),
            (REQUIRED, "member_has_provided_information_to_member"),
            ("member_requires_information", PROVIDED),
            ("board_is_required_to_provide_information", PROVIDED),
            ("board_requires_payment", PROVIDED),
            ("board_requires_information_from_board", PROVIDED),
            ("member_is_not_required_to_provide_information", PROVIDED),
            ("member_is_required_to_provide_information_to_member", PROVIDED),
            ("information_is_required", PROVIDED),
        )
    },
}
EVERY_RULE = {**RIGHT_RULES, **WRONG_RULES}


@pytest.mark.parametrize("rule", EVERY_RULE)
def test_the_sentence_is_checked_at_least_as_strictly_as_plain_words(rule):
    # The new reading has no part in the verdict on the plain sentence.
    assert read_sentence(PLAIN) is None
    refused_in_plain_words = bool(findings(**EVERY_RULE[rule], source=PLAIN))
    assert findings(**EVERY_RULE[rule]) or not refused_in_plain_words


@pytest.mark.parametrize("rule", RIGHT_RULES)
def test_a_right_rule_with_a_pair_for_each_part_passes(rule):
    assert not findings(**RIGHT_RULES[rule])


@pytest.mark.parametrize("rule", WRONG_RULES)
def test_a_wrong_rule_stays_refused(rule):
    assert findings(**WRONG_RULES[rule])


@pytest.mark.parametrize(
    "module",
    [
        # No case for one of the parts.
        {"keep": lambda required, provided, third: required},
        {"keep": lambda required, provided, third: not provided},
        # The two pairs don't share the case with the breach.
        {"keep": lambda *row: row[2] == (row[0] and row[1]) or row == (1, 0, 1)},
        # Two pairs share a case, but one without the breach.
        {
            "keep": lambda required, provided, third: not (required and provided),
            "formula": f"if {CONDITION}: {STANDARD}\nelse: payment_after_limit",
            "pays": lambda required, provided, third: (
                90 if required and not provided else 40 * (not provided)
            ),
            "helpers": [
                amount(
                    "payment_after_limit",
                    f"if {PROVIDED}: 0\nelse: {ORDINARY}",
                    lambda required, provided, third: 40 * (not provided),
                )
            ],
        },
        # The cases show the helper, not the payment.
        {"formula": BY_HELPER, "helpers": [APPLIES], "asserts": lambda *row: False},
        {
            "formula": BY_HELPER,
            "helpers": [APPLIES],
            "asserts": lambda required, provided, third: not provided,
        },
        # The payment is the same with and without the breach.
        {"formula": BY_HELPER, "helpers": [APPLIES], "worth": (40, 40)},
        # Forms that the reading doesn't know.
        {
            "formula": f"if {CONDITION}: {STANDARD}\nelif farm_is_leased: 0\n"
            f"else: {ORDINARY}",
            "pays": lambda required, provided, leased: (
                90 if required and not provided else 40 * (not leased)
            ),
            "facts": LEASED,
        },
        {
            "formula": BY_HELPER,
            "helpers": [
                judged(HELPER, f"{REQUIRED} == true and {PROVIDED} == false", breached)
            ],
        },
    ],
)
def test_a_right_rule_without_its_pairs_or_in_another_form_stays_refused(module):
    assert findings(**module)


def test_the_pairs_add_to_the_older_ones_and_need_their_cases(monkeypatch):
    found = []

    def spy(*args, **given):
        pairs = sentence_pairs(*args, **given)
        found.append(pairs)
        assert not sentence_pairs(*args, **{**given, "asserted_by_rule": {}})
        return pairs

    monkeypatch.setattr(case_opening, "sentence_pairs", spy)
    assert not findings()
    # Marked like every pair that may not displace an older one.
    assert found[0] and all(pair.one_version for pair in found[0])


def test_the_when_counts_as_before():
    # Not a right rule, but the check took it before, and this change refuses nothing.
    assert not findings(
        f"if {ENTERED}: {STANDARD}\nelse: {ORDINARY}",
        lambda required, provided, entered: entered,
    )


@pytest.mark.parametrize(
    "changes",
    [
        [("member", "holder")],
        [("Board", "Agency")],
        [("advance", "grant"), ("5 years", "12 years"), ("member’s", "member's")],
        [
            ("(vi)", "(c)"),
            (" and who", "\n  and who"),
            ("to the Board.", "to the Board.\n"),
        ],
    ],
)
def test_only_four_words_and_the_number_vary(changes):
    clause = SOURCE
    for old, new in changes:
        clause = clause.replace(old, new)
    assert clause != SOURCE and read_sentence(clause)


def test_every_word_and_mark_is_fixed():
    marker, sentence = SOURCE.split(" ", 1)
    parts = re.findall(r"\w+|\s|[^\w\s]", sentence)
    runs = itertools.combinations(range(len(parts) + 1), 2)
    shorter = ("".join(parts[:i] + parts[j:]) for i, j in runs)
    words = [i for i, part in enumerate(parts) if part[0].isalnum()]
    longer = ("".join([*parts[:i], "more ", *parts[i:]]) for i in words)
    other = ("".join([*parts[:i], "Else", *parts[i + 1 :]]) for i in words)
    # Without any run of words and marks, and with any one more or another one.
    for changed in itertools.chain(shorter, longer, other, [sentence + " more"]):
        assert read_sentence(f"{marker} {changed}") is None, changed


BEFORE = "(v) Advance The term advance means money that a member owes.\n\n"


def test_the_sentence_follows_another_clause_on_a_line_of_its_own():
    assert read_sentence(BEFORE + SOURCE, len(BEFORE))
    assert not findings(source=BEFORE + SOURCE)


LIMIT = "This rule applies only to members in default."
EXCEPTION = "This rule does not apply to members in default."
NAMED = {
    "member": (
        "In the case of a member",
        "for each of the member",
        "payment of the member shall",
    ),
    "Board": ("required by the Board", "information to the Board to", "to the Board."),
    "advance": ("due on such advance", "when such advance"),
}
FURTHER = (
    "subject to approval by the Board",
    "for members in default",
    "contingent on renewal",
    "but solely for delinquent members",
)
OTHERS = {
    # Something before, between or after the parts of the clause.
    "a limit after the marker": ("(vi) ", f"(vi) {LIMIT} "),
    "a limit on a line after the marker": ("(vi) ", f"(vi)\n{LIMIT}\n"),
    "a limit after the heading": ("Special rule ", f"Special rule {LIMIT} "),
    "a limit before the marker": ("(vi) ", f"{LIMIT} (vi) "),
    "a limit on a line before the marker": ("(vi) ", f"{LIMIT}\n\n(vi) "),
    "a limit after another clause": ("(vi) ", f"{BEFORE}{LIMIT}\n(vi) "),
    "another clause on the same line": ("(vi) ", f"{BEFORE.strip()} (vi) "),
    "no marker": ("(vi) ", ""),
    "an exception at the end": ("to the Board.", f"to the Board. {EXCEPTION}"),
    "an exception on the next line": ("to the Board.", f"to the Board.\n\n{EXCEPTION}"),
    "an exception in brackets": (
        "to the Board.",
        "to the Board. (except) members in default",
    ),
    "a later clause": (
        "to the Board.",
        f"to the Board.\n\n(vii) Exception {EXCEPTION}",
    ),
    # Four further conditions, each at three places.
    **{
        f"{words}, {place}": (old, new.format(words))
        for words in FURTHER
        for place, old, new in (
            ("in the result", "of 5 years,", "of 5 years, {},"),
            ("in the amounts", "made under this part", "made under this part {}"),
            ("at the end", "to the Board.", "to the Board, {}."),
        )
    },
    # The same word has to come back.
    **{
        f"another word in {place!r}": (place, place.replace(word, other))
        for word, other in (
            ("member", "owner"),
            ("Board", "Agency"),
            ("advance", "farm"),
        )
        for place in NAMED[word]
    },
    "a condition before it": ("(vi) Special rule In", "(vi) If the farm is sold, in"),
    "another heading": ("Special rule", "Special rule for farms"),
    "no heading": ("Special rule In", "In"),
    "two words for the person": (
        "In the case of a member",
        "In the case of a new member",
    ),
    "a condition after the date": (
        "entered repayment;",
        "entered repayment, if the farm is sold;",
    ),
    "only the first item": (
        "; and (II) determined pursuant to this clause until the date "
        "on which the member provides such information to the Board.",
        ".",
    ),
    "another second item": ("(II) determined", "(II) if the farm is sold, determined"),
    "a later sentence": (
        "to the Board.",
        "to the Board. This applies to leased farms only.",
    ),
    "payment as the date": ("entered repayment;", "received payment;"),
    "an adjective more": ("a standard repayment", "a reduced standard repayment"),
    "another amount": ("outstanding principal", "outstanding interest"),
}


def test_the_authority_has_a_name():
    assert read_sentence(SOURCE.replace("Board", "law")) is None


def without_the_reading(monkeypatch, *args, **kwargs):
    """What the check says when no sentence is read anew."""

    with monkeypatch.context() as patch:
        patch.setattr(case_opening, "sentence_pairs", lambda *_args, **_given: set())
        return [str(issue) for issue in findings(*args, **kwargs)]


@pytest.mark.parametrize("change", OTHERS)
def test_every_other_sentence_is_left_alone(change, monkeypatch):
    old, new = OTHERS[change]
    assert SOURCE.count(old) == 1
    source = SOURCE.replace(old, new)
    assert read_sentence(source) is None
    before = without_the_reading(monkeypatch, source=source)
    assert [str(issue) for issue in findings(source=source)] == before
    # Only a condition before the whole sentence is one that the check can read.
    assert before or change == "a condition before it", change


# Each sentence with a yes-or-no output, its effect words as the output's name, the fact
# that the check asks for, and one that it doesn't take. The first is 26 U.S.C. 139G(b).
EARLIER = [
    (
        "(b) Inclusion in gross income In the case of a Settlement Trust which has been "
        "assigned payments described in subsection (a), gross income shall include such "
        "payments when received by such Settlement Trust pursuant to the assignment and "
        "shall have the same character as if such payments were received by the Native "
        "Corporation.",
        "gross_income_includes_payments",
        "settlement_trust_received_payments",
        "settlement_trust_has_been_assigned_payments",
        "when received by such",
    ),
    (
        "(b) Credit In the case of an individual who is married, the credit shall be "
        "allowed only when a joint return is filed.",
        "credit_is_allowed",
        "joint_return_is_filed",
        "individual_is_married",
        "when a joint return",
    ),
    (
        "(b) Date In the case of a claim that is filed by mail, the filing date shall be "
        "the date of receipt except when the envelope bears a legible postmark.",
        "filing_date_is_date_of_receipt",
        "envelope_bears_legible_postmark",
        "claim_is_filed_by_mail",
        "when the envelope",
    ),
    (
        "(b) End In the case of an employee who is on leave, coverage shall cease when "
        "the employer terminates the plan.",
        "coverage_ceases",
        "employer_terminates_plan",
        "employee_is_on_leave",
        "when the employer",
    ),
    (
        "(b) Pension In the case of an employee who retires, the pension shall equal the "
        "rate in force when service ended, provided that no pension shall be paid if "
        "contributions are refunded.",
        "pension_is_paid",
        "contributions_are_refunded",
        "employee_retires",
        "when service ended, provided that no pension shall be paid if",
    ),
    (
        "(b) Severance In the case of an employee who, because of illness, is absent "
        "when the plant closes, severance pay shall be based on regular wages.",
        "severance_pay_is_based_on_regular_wages",
        "plant_closes",
        "employee_is_ill",
        "when the plant",
    ),
]


@pytest.mark.parametrize("law", EARLIER, ids=[law[1] for law in EARLIER])
def test_earlier_sentences_keep_their_condition_and_verdict(law, monkeypatch):
    source, output, taken, refused, condition = law
    assert sc._source_exception_condition_text(source).startswith(condition)
    verdicts = []
    for fact, turned in itertools.product((taken, refused), (False, True)):
        formula = f"not {fact}" if turned else fact
        module = {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": CITATION}},
            "inputs": [{"name": fact, **FACT}],
            "rules": [
                {
                    "name": output,
                    "kind": "derived",
                    **JUDGMENT,
                    "source": f"{CITATION}/b",
                    "versions": [{"effective_from": "2020-01-01", "formula": formula}],
                }
            ],
        }
        cases = [
            {
                "name": f"case {value}",
                "period": "2026",
                "input": {f"{LOCAL}#input.{fact}": value},
                "output": {
                    f"{LOCAL}#{output}": "holds" if value != turned else "not_holds"
                },
            }
            for value in (True, False)
        ]
        now = [str(issue) for issue in analyze(module, cases, source)]
        with monkeypatch.context() as patch:
            patch.setattr(case_opening, "sentence_pairs", lambda *_a, **_k: set())
            assert now == [str(issue) for issue in analyze(module, cases, source)]
        verdicts.append(bool(now))
    # One of the two ways round shows the condition, and the opening never does.
    assert not all(verdicts[:2]) and all(verdicts[2:])
