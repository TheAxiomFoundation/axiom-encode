"""Pairs of cases on an opening that states a duty and its breach.

The laws, the modules and the cases are made up, but for one sentence of title 26.
"""

from __future__ import annotations

import functools
import itertools

import pytest
import yaml

from axiom_encode.harness import case_opening
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.case_opening import opening_pairs, read_clause

CITATION = "us/statute/99/9997"
LOCAL = "us:statutes/99/9997"
SOURCE = (
    "(c) Special rule In the case of a member who is required by the Board to report "
    "the harvest of the farm, and who does not report such harvest, the yearly dues "
    "of the member shall be the late dues, based on the opening balance of the account "
    "when such account entered the register."
)
COMPLY = SOURCE.replace("not report such harvest", "not comply with such requirement")
REQUIRED = "member_is_required_to_report_harvest"
REPORTED = "member_reported_harvest"
ENTERED = "account_entered_register"
CONDITION = f"{REQUIRED} and not {REPORTED}"
RIGHT = f"if {CONDITION}: late_dues\nelse: ordinary_dues"
HELPER = "late_dues_apply"
BY_HELPER = f"if {HELPER}: late_dues\nelse: ordinary_dues"
MONEY = {"entity": "Person", "dtype": "Money", "unit": "USD", "period": "Year"}
FACT = {"entity": "Person", "dtype": "Boolean", "period": "Year"}
JUDGMENT = {"entity": "Person", "dtype": "Judgment", "period": "Year"}


def breached(required, reported, entered):
    return required and not reported


def findings(
    formula=RIGHT,
    late=breached,
    source=SOURCE,
    *,
    helpers=(),
    facts=(REQUIRED, REPORTED, ENTERED),
    output="yearly_dues",
    versions=None,
    keep=lambda *row: True,
    asserts=lambda *row: True,
    amounts=("late_dues", "ordinary_dues"),
    worth=(90, 40),
):
    """The exception-pair findings.

    ``late`` works out for three facts whether the module gives the late dues, or how
    much it gives, and ``helpers`` adds rules, each with its formula and its own result.
    """

    def rule(name, text, kind):
        return {
            "name": name,
            "kind": "derived",
            **kind,
            "source": f"{CITATION}/c",
            "versions": [{"effective_from": "2020-01-01", "formula": text}],
        }

    rules = [rule(output, formula, MONEY)]
    rules[0]["versions"] += versions or []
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
            dues = late(*row)
            results[output] = worth[not dues] if isinstance(dues, bool) else dues
        cases.append(
            {
                "name": f"case {row}",
                "period": "2026",
                "input": {f"{LOCAL}#input.{k}": v for k, v in given.items()},
                "output": {f"{LOCAL}#{k}": v for k, v in results.items()},
            }
        )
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


def judged(name, text, result):
    return (
        name,
        text,
        JUDGMENT,
        lambda *row: "holds" if result(*row) else "not_holds",
    )


APPLIES = judged(HELPER, CONDITION, breached)


@pytest.mark.parametrize(
    "module",
    [
        {},
        {"source": COMPLY},
        {"formula": BY_HELPER, "helpers": [APPLIES]},
        {"formula": f"if not {REQUIRED} or {REPORTED}: ordinary_dues\nelse: late_dues"},
        # The ordinary dues have a condition of their own.
        {
            "formula": f"if {CONDITION}: late_dues\nelse: ordinary_dues_owed",
            "late": lambda required, reported, leased: (
                90 if required and not reported else 40 * (not leased)
            ),
            "facts": (REQUIRED, REPORTED, "farm_is_leased"),
            "helpers": [
                (
                    "ordinary_dues_owed",
                    "if farm_is_leased: 0\nelse: ordinary_dues",
                    MONEY,
                    lambda required, reported, leased: 40 * (not leased),
                )
            ],
        },
        # The second fact says what the member didn't do.
        {
            "formula": f"if {REQUIRED} and member_did_not_report_harvest: late_dues\n"
            "else: ordinary_dues",
            "late": lambda required, unreported, entered: required and unreported,
            "facts": (REQUIRED, "member_did_not_report_harvest", ENTERED),
        },
        {
            "formula": "if not member_is_not_required_to_report_harvest and not "
            f"{REPORTED}: late_dues\nelse: ordinary_dues",
            "late": lambda free, reported, entered: not free and not reported,
            "facts": ("member_is_not_required_to_report_harvest", REPORTED, ENTERED),
        },
        # "Requirement" for "required", and the verb "comply".
        {
            "formula": f"if {REQUIRED} and not member_complied: late_dues\n"
            "else: ordinary_dues",
            "source": COMPLY,
            "facts": (REQUIRED, "member_complied", ENTERED),
        },
        {
            "formula": f"if harvest_requirement and not {REPORTED}: late_dues\n"
            "else: ordinary_dues",
            "facts": ("harvest_requirement", REPORTED, ENTERED),
        },
        {
            "formula": "if harvest_requirement and not "
            "member_complies_with_requirement: late_dues\nelse: ordinary_dues",
            "source": COMPLY,
            "facts": (
                "harvest_requirement",
                "member_complies_with_requirement",
                ENTERED,
            ),
        },
    ],
)
def test_a_right_rule_with_a_pair_for_each_part_passes(module):
    assert not findings(**module)


XOR = f"({CONDITION}) or (not {REQUIRED} and {REPORTED})"
WRONG = {
    "turned round": {
        "formula": f"if {CONDITION}: ordinary_dues\nelse: late_dues",
        "late": lambda *row: not breached(*row),
    },
    "turned round after a right helper": {
        "formula": f"if {HELPER}: ordinary_dues\nelse: late_dues",
        "late": lambda *row: not breached(*row),
        "helpers": [APPLIES],
    },
    "for everybody": {"formula": "late_dues", "late": lambda *row: True},
    "only the duty": {
        "formula": f"if {REQUIRED}: late_dues\nelse: ordinary_dues",
        "late": lambda required, reported, entered: required,
    },
    "only the breach": {
        "formula": f"if not {REPORTED}: late_dues\nelse: ordinary_dues",
        "late": lambda required, reported, entered: not reported,
    },
    "one part is enough": {
        "formula": f"if {REQUIRED} or not {REPORTED}: late_dues\nelse: ordinary_dues",
        "late": lambda required, reported, entered: required or not reported,
    },
    "a duty that is done": {
        "formula": f"if {REQUIRED} and {REPORTED}: late_dues\nelse: ordinary_dues",
        "late": lambda required, reported, entered: required and reported,
    },
    "no duty": {
        "formula": f"if not {REQUIRED} and not {REPORTED}: late_dues\n"
        "else: ordinary_dues",
        "late": lambda required, reported, entered: not required and not reported,
    },
    "also without a duty that is done": {
        "formula": f"if not ({XOR}): ordinary_dues\nelse: late_dues",
        "late": lambda required, reported, entered: required != reported,
    },
    "one more fact": {
        "formula": f"if {CONDITION} and farm_is_leased: late_dues\nelse: ordinary_dues",
        "late": lambda required, reported, leased: (
            breached(required, reported, 0) and leased
        ),
        "facts": (REQUIRED, REPORTED, "farm_is_leased"),
    },
    "one more fact in the result": {
        "formula": f"if {CONDITION}: (if farm_is_leased: late_dues else: "
        "ordinary_dues)\nelse: ordinary_dues",
        "late": lambda required, reported, leased: (
            breached(required, reported, 0) and leased
        ),
        "facts": (REQUIRED, REPORTED, "farm_is_leased"),
    },
    "one more fact behind the result": {
        "formula": f"if {CONDITION}: late_dues_owed\nelse: ordinary_dues",
        "late": lambda required, reported, leased: (
            breached(required, reported, 0) and leased
        ),
        "facts": (REQUIRED, REPORTED, "farm_is_leased"),
        "helpers": [
            (
                "late_dues_owed",
                "if farm_is_leased: late_dues\nelse: ordinary_dues",
                MONEY,
                lambda required, reported, leased: 90 if leased else 40,
            )
        ],
    },
    "one more fact two rules behind the result": {
        "formula": f"if {CONDITION}: late_dues_owed\nelse: ordinary_dues",
        "late": lambda required, reported, leased: (
            breached(required, reported, 0) and leased
        ),
        "facts": (REQUIRED, REPORTED, "farm_is_leased"),
        "helpers": [
            (
                "late_dues_owed",
                "late_dues_kept",
                MONEY,
                lambda required, reported, leased: 90 if leased else 40,
            ),
            (
                "late_dues_kept",
                "if farm_is_leased: late_dues\nelse: ordinary_dues",
                MONEY,
                lambda required, reported, leased: 90 if leased else 40,
            ),
        ],
    },
    "turned round in a match": {
        "formula": f"match {HELPER}:\n  false => late_dues\n  true => ordinary_dues",
        "late": lambda *row: not breached(*row),
        "helpers": [APPLIES],
    },
    "both dues": {
        "formula": f"if {CONDITION}: late_dues + ordinary_dues\nelse: ordinary_dues",
        "late": lambda required, reported, entered: (
            130 if required and not reported else 40
        ),
    },
    "something added to both results": {
        "formula": f"(if {CONDITION}: late_dues else: ordinary_dues) + 0",
    },
    "turned round in a later version": {
        "formula": BY_HELPER,
        "helpers": [APPLIES],
        "versions": [
            {
                "effective_from": "2030-01-01",
                "formula": f"if {HELPER}: ordinary_dues\nelse: late_dues",
            }
        ],
    },
    "another output": {"output": "yearly_dues_on_paper"},
    "the late dues in both results": {
        "amounts": ("late_dues", "late_dues_before"),
        "formula": f"if {CONDITION}: late_dues\nelse: late_dues_before",
    },
    "no word of the result": {
        "amounts": ("yearly_dues_then", "ordinary_dues"),
        "formula": f"if {CONDITION}: yearly_dues_then\nelse: ordinary_dues",
    },
    # The words of the names.
    "a duty to report something else": {
        "formula": f"if member_is_required_to_report_income and not {REPORTED}: "
        "late_dues\nelse: ordinary_dues",
        "facts": ("member_is_required_to_report_income", REPORTED, ENTERED),
    },
    "another act": {
        "formula": f"if {REQUIRED} and not member_reported_income: late_dues\n"
        "else: ordinary_dues",
        "facts": (REQUIRED, "member_reported_income", ENTERED),
    },
    "an act on a tax": {
        "formula": f"if {REQUIRED} and not member_reported_harvest_tax: late_dues\n"
        "else: ordinary_dues",
        "facts": (REQUIRED, "member_reported_harvest_tax", ENTERED),
    },
    "turned round, with a generic word": {
        "source": SOURCE.replace("the late dues", "the sum of the late dues"),
        "amounts": ("ordinary_sum", "charge"),
        "formula": f"if {CONDITION}: ordinary_sum\nelse: charge",
    },
    "turned round, with a word of the opening": {
        "source": SOURCE.replace("the late dues", "the late dues of such member"),
        "amounts": ("member_dues", "charge"),
        "formula": f"if {CONDITION}: member_dues\nelse: charge",
    },
    "no word for the duty": {
        "formula": f"if member_has_farm and not {REPORTED}: late_dues\n"
        "else: ordinary_dues",
        "facts": ("member_has_farm", REPORTED, ENTERED),
    },
    "no word for the act": {
        "formula": f"if {REQUIRED} and not member_has_harvest: late_dues\n"
        "else: ordinary_dues",
        "facts": (REQUIRED, "member_has_harvest", ENTERED),
    },
    "an act still to do": {
        "formula": f"if {REQUIRED} and not member_is_to_report_harvest: late_dues\n"
        "else: ordinary_dues",
        "facts": (REQUIRED, "member_is_to_report_harvest", ENTERED),
    },
    "either fact could be the duty": {
        "formula": "if member_reported_required_harvest and not "
        "required_report_of_harvest: late_dues\nelse: ordinary_dues",
        "facts": (
            "member_reported_required_harvest",
            "required_report_of_harvest",
            ENTERED,
        ),
    },
}


@pytest.mark.parametrize("rule", WRONG)
def test_a_rule_that_does_not_say_the_clause_stays_refused(rule):
    assert findings(**WRONG[rule])


@pytest.mark.parametrize(
    "module",
    [
        # No case for one of the parts.
        {"keep": lambda required, reported, entered: required},
        {"keep": lambda required, reported, entered: not reported},
        # The two pairs don't share the case with the breach.
        {"keep": lambda *row: row[2] == (row[0] and row[1]) or row == (1, 0, 1)},
        # Two pairs share a case, but one without the breach.
        {
            "keep": lambda required, reported, entered: not (required and reported),
            "formula": f"if {CONDITION}: late_dues\nelse: ordinary_dues_owed",
            "late": lambda required, reported, entered: (
                90 if required and not reported else 40 * (not reported)
            ),
            "helpers": [
                (
                    "ordinary_dues_owed",
                    f"if {REPORTED}: 0\nelse: ordinary_dues",
                    MONEY,
                    lambda required, reported, entered: 40 * (not reported),
                )
            ],
        },
        # The cases show the helper, not the dues.
        {
            "formula": BY_HELPER,
            "helpers": [APPLIES],
            "asserts": lambda *row: False,
        },
        {
            "formula": BY_HELPER,
            "helpers": [APPLIES],
            "asserts": lambda required, reported, entered: not reported,
        },
        # More than one condition in a row.
        {
            "formula": f"if {CONDITION}: late_dues\nelif farm_is_leased: 0\n"
            "else: ordinary_dues",
            "late": lambda required, reported, leased: (
                90 if required and not reported else 40 * (not leased)
            ),
            "facts": (REQUIRED, REPORTED, "farm_is_leased"),
        },
        # The dues are the same with and without the breach.
        {"formula": BY_HELPER, "helpers": [APPLIES], "worth": (40, 40)},
    ],
)
def test_a_right_rule_without_both_pairs_stays_refused(module):
    assert findings(**module)


def test_the_pairs_add_to_the_older_ones_and_need_their_cases(monkeypatch):
    found = []

    def spy(witnesses, branch, **given):
        pairs = opening_pairs(witnesses, branch, **given)
        found.append(pairs)
        assert not opening_pairs(witnesses, branch, **{**given, "asserted_by_rule": {}})
        return pairs

    monkeypatch.setattr(case_opening, "opening_pairs", spy)
    assert not findings()
    # Marked like every pair that may not displace an older one.
    assert found[0] and all(pair.one_version for pair in found[0])


def test_the_when_counts_as_before():
    # Not a right rule, but the check took it before, and this change refuses nothing.
    assert not findings(
        f"if {ENTERED}: late_dues\nelse: ordinary_dues",
        lambda required, reported, entered: entered,
    )


FORMS = {
    "no heading": ("(c) Special rule In", "In"),
    "nobody named": (" by the Board", ""),
    "a list of one result": ("shall be the", "shall be— (I) the"),
    "principal due on it": (
        "opening balance of the account",
        "principal due on such account",
    ),
    "no adjective": ("opening balance", "balance"),
    "an event without an article": ("entered the register.", "entered arrears;"),
}


@pytest.mark.parametrize("form", FORMS)
def test_the_clause_has_few_other_forms(form):
    assert SOURCE.count(FORMS[form][0]) == 1
    assert not findings(source=SOURCE.replace(*FORMS[form]))


# One change each, after which the clause may say something else.
OTHERS = {
    "a sentence before it": ("(c) Special rule In", "(c) Dues are due. In"),
    "one part only": (", and who does not report such harvest,", ","),
    "a second part that is no breach": (
        "who does not report such harvest",
        "who does not own such farm",
    ),
    "a duty of a list": ("of the farm, and who", "of the farm, the income, and who"),
    "a fact and no duty": ("is required by the Board", "is asked by the Board"),
    "a result for somebody else": ("dues of the member", "dues of the farm"),
    "a result that ends": ("shall be the late dues", "shall cease to be the late dues"),
    "another amount": ("balance of the account", "income of the account"),
    "an amount that isn't measured": ("based on the", "in addition to the"),
    "a day of something else": ("such account entered", "such farm entered"),
    "another account": ("when such account", "when the account"),
    "another event": ("entered the register", "left the register"),
    "a receipt": ("entered the register", "received the register"),
    "a payment status": ("entered the register", "entered payment"),
    "the receipt": ("entered the register", "entered the receipt"),
    "a longer event": ("the register.", "the register of paid farms."),
    "a proviso": (
        "the register.",
        "the register, provided that no dues shall be paid if the farm is sold.",
    ),
    "a second result": ("the register.", "the register; and nothing in July."),
    "a remark in brackets": ("the late dues,", "the late dues (a fine),"),
    **{
        f'"{word}" in the result': ("the late dues,", f"the late dues, {word} so,")
        for word in (
            "if when whenever where while until unless except only provided before "
            "after upon and or not no shall may must which that who cease ceasing "
            "begin beginning end ended terminate terminating"
        ).split()
    },
    "a condition in the duty": ("of the farm, and", "of the farm if it is sold, and"),
    "a breach by a day": ("such harvest,", "such harvest by the first day,"),
    "a breach of something else": ("such harvest,", "such income,"),
    "no end of the sentence": ("the register.", "the register"),
}


@pytest.mark.parametrize(
    "later",
    [
        "the register; provided that no dues shall be paid if the farm is sold.",
        "the register. This subsection shall not apply if the farm is sold.",
    ],
)
def test_a_later_condition_keeps_its_own_demand(later):
    issues = findings(source=SOURCE.replace("the register.", later))
    assert "the farm is sold" in str(issues)


@pytest.mark.parametrize("change", OTHERS)
def test_every_other_clause_is_left_alone(change):
    assert SOURCE.count(OTHERS[change][0]) == 1
    clause = SOURCE.replace(*OTHERS[change])
    assert read_clause(clause) is None


@pytest.mark.parametrize(
    ("clause", "condition"),
    [
        # 26 U.S.C. 139G(b): the payments count when they are received.
        (
            "(b) Inclusion in gross income In the case of a Settlement Trust which has "
            "been assigned payments described in subsection (a), gross income shall "
            "include such payments when received by such Settlement Trust pursuant to "
            "the assignment and shall have the same character as if such payments were "
            "received by the Native Corporation.",
            "when received by such",
        ),
        (
            "In the case of an individual who is married, the credit shall be allowed "
            "only when a joint return is filed.",
            "when a joint return",
        ),
        (
            "In the case of a claim that is filed by mail, the filing date shall be the "
            "date of receipt except when the envelope bears a legible postmark.",
            "when the envelope",
        ),
        (
            "In the case of an employee who is on leave, coverage shall cease when the "
            "employer terminates the plan.",
            "when the employer",
        ),
        (
            "In the case of an employee who retires, the pension shall equal the rate "
            "in force when service ended, provided that no pension shall be paid if "
            "contributions are refunded.",
            "when service ended, provided that no pension shall be paid if",
        ),
        (
            "In the case of an employee who, because of illness, is absent when the "
            "plant closes, severance pay shall be based on regular wages.",
            "when the plant",
        ),
        (SOURCE, "when such account"),
    ],
)
def test_the_first_when_stays_the_condition(clause, condition):
    assert sc._source_exception_condition_text(clause).startswith(condition)
    assert read_clause(clause) is None or clause == SOURCE
