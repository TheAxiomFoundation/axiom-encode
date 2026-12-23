"""A list of a formula's items that takes one of them from another section.

The provisions, modules and cases are made up, in the words of a New Zealand Act.
"""

import math
import re
import time

import pytest
import yaml

from axiom_encode.harness import formula_references as fr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/statute/act/public/1999/0042/section/ke-1"
ACT = "nz:statutes/act/public/1999/0042/section/"
OUTPUT = "tests/formula-branch-unwitnessed"
FORMULA_CLAUSE, LIST_CLAUSE = (OUTPUT, 2), (OUTPUT, 3)

FORMULA = "(prescribed amount − net kite income − gifts) × weekly periods ÷ 52"
ITEM = (
    "net kite income is the net kite income, calculated using the formula in section "
    "KE 3"
)
PERSONS = (
    ", for a relationship period containing the entitlement period, of—\ni\n"
    "the person; or\nii\nthe person and their partner"
)
PRESCRIBED = "prescribed amount is $36,000"
GIFTS = "gifts is the value of the kites that the person gave away"


def section(formula=FORMULA, item=ITEM + PERSONS, before=PRESCRIBED, after=GIFTS):
    return (
        "Kite credit\n1\n"
        "A person who qualifies under section KC 3 is entitled to a kite credit equal "
        "to an amount calculated using the formula in subsection (2).\n"
        f"Formula\n2\nThe formula is—\n{formula}.\n"
        "Definition of items in formula\n3\nIn the formula,—\n"
        f"a\n{before}:\nb\n{item}:\nc\n{after}:\nd\n"
        "weekly periods is the number of whole weeks in the entitlement period.\n"
    )


TEXT = section()
CREDIT = "if person_qualifies: formula_amount else: 0"


def amount(rest="prescribed_amount - net_kite_income - gifts", low="net_kite_income"):
    """The formula, which gives no credit once the income is too high."""
    share = f"({rest}) * weekly_periods / weeks_in_year"
    return f"if {low} < prescribed_amount: {share} else: 0"


GIVEN = [
    dict(net_kite_income=income, gifts=10, weekly_periods=weeks, person_qualifies=met)
    for income, weeks, met in [(20000, 26, True), (9000, 13, True), (20000, 26, False)]
]
EITHER_INCOME = [
    dict(
        {key: value for key, value in given.items() if key != "net_kite_income"},
        net_kite_income_of_person=given["net_kite_income"],
        net_kite_income_of_couple=given["net_kite_income"] + 500,
        has_partner=bool(place),
    )
    for place, given in enumerate(GIVEN)
]


def work_out(formula, values):
    formula = re.sub(r"^if (.+?): (.+) else: (.+)$", r"(\2) if \1 else \3", formula)
    return eval(formula, {"ceil": math.ceil, "max": max}, values)


def analyse(rules, given=GIVEN, *, text=TEXT, imports=None, constants=None):
    """Analyse a module. ``rules`` maps each output to its formula.

    The first rule quotes subsections (2) and (3), and the last one subsection (1).
    A formula paired with a text quotes that text. ``imports`` maps each imported
    name to its section and to the value that the cases work with.
    """

    credit, formula_text, items = (
        re.search(pattern, text, re.DOTALL)[0]
        for pattern in (
            r"A person who.*?\.(?=\n)",
            r"The formula is.*?\.(?=\n)",
            r"In the formula,.*?(?=;|:\nc\n)",
        )
    )
    constants = {"prescribed_amount": 36000, "weeks_in_year": 52} | (constants or {})
    imports = imports or {}
    module = dict(
        format="rulespec/v1",
        module=dict(source_verification=dict(corpus_citation_path=NZ)),
        imports=[f"{ACT}{place}#{name}" for name, (place, _) in imports.items()],
        rules=[
            dict(
                name=name,
                kind="parameter",
                dtype="Money" if name == "prescribed_amount" else "Count",
                source="Kites Act 1999, section KE 1",
                versions=[dict(effective_from="2026-04-01", formula=str(value))],
            )
            for name, value in constants.items()
        ],
    )
    names = list(rules)
    for name, formula in rules.items():
        formula, quotes = formula if isinstance(formula, tuple) else (formula, [])
        quotes = quotes or (
            ([formula_text, items] if name == names[0] else [])
            + ([credit] if name == names[-1] else [])
        )
        atoms = [
            dict(
                path="versions[0].formula",
                kind="formula",
                source=dict(corpus_citation_path=NZ, excerpt=quote),
            )
            for quote in quotes
        ]
        atoms += [
            {
                "path": "versions[0].formula",
                "kind": "import",
                "import": dict(
                    target=f"{ACT}{place}#{imported}",
                    output=imported,
                    hash="sha256:" + "0" * 64,
                ),
            }
            for imported, (place, _) in imports.items()
            if imported in formula
        ]
        rules[name] = formula
        module["rules"].append(
            dict(
                name=name,
                kind="derived",
                entity="Person",
                dtype="Money",
                period="Year",
                source="Kites Act 1999, section KE 1",
                metadata=dict(proof=dict(atoms=atoms)),
                versions=[dict(effective_from="2026-04-01", formula=formula)],
            )
        )
    cases = []
    for number, inputs in enumerate(given):
        values = (
            constants | inputs | {name: value for name, (_, value) in imports.items()}
        )
        while missing := [name for name in rules if name not in values]:
            for name in missing:
                try:
                    values[name] = work_out(rules[name], values)
                except NameError:
                    continue
        cases.append(
            dict(
                name=f"case {number}",
                period="2027",
                input={f"{ACT}ke-1#input.{key}": inputs[key] for key in inputs},
                output={f"{ACT}ke-1#{name}": values[name] for name in rules},
            )
        )
    marks = [
        [match.start(), match.end(), kind]
        for kind, pattern in [
            ("label", r"(?m)^(?:\d+|[a-z]|ii)(?=\n)"),
            ("citation", r"sections? K[CE] \d"),
        ]
        for match in re.finditer(pattern, text)
    ]
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, allow_unicode=True),
        text,
        corpus_citation_path=NZ,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(
            sorted(marks), body=text, citation_path=NZ
        ),
    )
    return yaml.safe_dump(module, allow_unicode=True), analysis.issues


def found(rules, given=GIVEN, **options):
    """The check and the clause of each finding."""

    return {
        (
            issue.check.removeprefix("complete-source-unit:"),
            int(clause[1])
            if (clause := re.search(r"formula clause (\d+)", issue))
            else None,
        )
        for issue in analyse(rules, given, **options)[1]
    }


def draft(text=TEXT, formula=None, **options):
    """The findings of a module with a rule for the formula and one for the credit."""

    rules = {"formula_amount": formula or amount(), "kite_credit": CREDIT}
    return found(rules, text=text, **options)


def test_an_input_named_for_the_item_shows_the_list():
    # On main, the list in subsection (3) asks for a test of its own.
    assert draft() == set()


@pytest.mark.parametrize(
    "sign, expected", [("/", set()), ("*", {FORMULA_CLAUSE, LIST_CLAUSE})]
)
def test_a_rule_that_picks_the_item_may_quote_the_list(sign, expected):
    # On main, a rule that quotes the list must use its $36,000 itself.
    pick = "if has_partner: net_kite_income_of_couple else: net_kite_income_of_person"
    formula = (
        "(prescribed_amount - picked - gifts) * weekly_periods "
        + sign
        + " weeks_in_year"
    )
    listed, printed = (
        re.search(pattern, TEXT, re.DOTALL)[0]
        for pattern in (r"In the formula,.*?KE 3", r"The formula is.*?52\.")
    )
    rules = {
        "picked": (pick, [listed]),
        "formula_amount": (formula, [printed]),
        "kite_credit": CREDIT,
    }
    assert found(rules, EITHER_INCOME) == expected


@pytest.mark.parametrize("place, expected", [("ke-3", set()), ("ke-4", {LIST_CLAUSE})])
def test_an_import_counts_only_from_the_cited_section(place, expected):
    given = [
        {key: value for key, value in inputs.items() if key != "net_kite_income"}
        for inputs in GIVEN
    ]
    imports = {"net_kite_income": (place, 20000)}
    formula = amount().replace(
        "net_kite_income < prescribed_amount", "person_qualifies"
    )
    assert draft(formula=formula, given=given, imports=imports) == expected


@pytest.mark.parametrize(
    "rest, expected",
    [
        ("prescribed_amount - gifts", {LIST_CLAUSE}),
        ("prescribed_amount - gifts - 2", {LIST_CLAUSE}),
        ("prescribed_amount - gifts - weeks_in_year", {LIST_CLAUSE}),
        ("prescribed_amount - gifts - net_kite_income_assumed", {LIST_CLAUSE}),
        ("prescribed_amount - gifts - net_income", {LIST_CLAUSE}),
        ("prescribed_amount - gifts - net_kite_income * 0", {LIST_CLAUSE}),
        ("top_income - net_kite_income - gifts", {LIST_CLAUSE}),
        ("prescribed_amount - net_kite_income", {LIST_CLAUSE}),
        ("prescribed_amount + net_kite_income", {FORMULA_CLAUSE}),
    ],
    ids=[
        "left out",
        "a label's number",
        "another printed number",
        "made-up constant",
        "input with another name",
        "without effect",
        "the list's own amount only in the condition",
        "another item left out",
        "the formula itself wrong",
    ],
)
def test_a_wrong_item_or_formula_stays_refused(rest, expected):
    # The formula's own demand can't tell one subtraction from two, so it lets
    # all but the last pass. Only the list's demand refuses them.
    given = [dict(inputs, net_income=300, top_income=40000) for inputs in GIVEN]
    constants = {"net_kite_income_assumed": 20000} if "assumed" in rest else {}
    findings = draft(formula=amount(rest), given=given, constants=constants)
    assert findings & {FORMULA_CLAUSE, LIST_CLAUSE} == expected


def test_a_made_up_number_is_also_ungrounded():
    module, _issues = analyse(
        {"formula_amount": amount("prescribed_amount - 20000 - gifts")}, GIVEN
    )
    assert vp.find_ungrounded_numeric_issues(
        module, source_text=TEXT, source_citation_path=NZ
    ) == [
        "Ungrounded generated numeric literal: 20000 does not appear as a "
        "substantive numeric value in the source text."
    ]


def test_the_lists_own_amount_must_be_read():
    share = "(top_income - net_kite_income - gifts) * weekly_periods / weeks_in_year"
    given = [dict(inputs, top_income=40000) for inputs in GIVEN]
    formula = f"if person_qualifies: {share} else: 0"
    assert draft(formula=formula, given=given) == {LIST_CLAUSE}


@pytest.mark.parametrize(
    "condition, constants",
    [
        ("income_limit > 1", {"income_limit": 36000}),
        ("net_kite_income > 1", {"kites_in_a_box": 3}),
    ],
    ids=["read by the condition", "not read"],
)
def test_another_constant_with_a_listed_number_does_no_harm(condition, constants):
    formula = amount().replace("net_kite_income < prescribed_amount", condition)
    assert draft(formula=formula, constants=constants) == set()


@pytest.mark.parametrize("limit", ["> 19999", "< 20001"])
def test_an_amount_that_only_a_condition_reads_does_not_count(limit):
    # The first case has an income of 20,000, at the edge of the condition.
    share = "(prescribed_amount - gifts - extra) * weekly_periods / weeks_in_year"
    formula = f"if net_kite_income {limit}: {share} else: 0"
    given = [dict(inputs, extra=5) for inputs in GIVEN]
    assert LIST_CLAUSE in draft(formula=formula, given=given)


def test_a_result_in_whole_dollars_can_follow_the_item():
    share = "(prescribed_amount - net_kite_income - gifts) * weekly_periods"
    formula = (
        f"if net_kite_income < prescribed_amount: ceil({share} / weeks_in_year) else: 0"
    )
    assert LIST_CLAUSE not in draft(formula=formula)


def test_an_input_that_is_no_amount_is_left_alone():
    given = [dict(inputs, net_kite_income_source="wages") for inputs in GIVEN]
    formula = amount().replace(
        "net_kite_income < prescribed_amount", "net_kite_income_source == 'wages'"
    )
    assert draft(formula=formula, given=given) == set()


def test_an_unquoted_item_is_refused_with_advice():
    printed = re.search(r"The formula is.*?52\.", TEXT, re.DOTALL)[0]
    rules = {"formula_amount": (amount(), [printed]), "kite_credit": CREDIT}
    _module, issues = analyse(dict(rules))
    assert found(rules) == {("formula-output/branch-without-output", 3)}
    assert "takes `net kite income` from section KE 3" in issues[0]


@pytest.mark.parametrize(
    "item",
    [
        "net kite income is calculated using the formula in section KE 3",
        "net kite income is the amount calculated under section KE 3(2)(b)",
        "net kite income means the person’s Kite Start net kite income for the tax "
        "year, as computed under section KE 3 (Meaning of net kite income), for the "
        "tax year",
    ],
)
def test_other_words_for_the_same_reference(item):
    assert draft(section(item=item)) == set()


@pytest.mark.parametrize(
    "item",
    [
        f"{ITEM}, less $500",
        f"{ITEM}, plus the prizes",
        f"{ITEM} divided by 2",
        f"{ITEM}, treating losses as zero",
        f"{ITEM}, for the tax year ignoring losses",
        f"{ITEM}, for the tax year annualised",
        f"{ITEM}, for the tax year before",
        f"{ITEM}, if positive",
        f"{ITEM} or, if less, the greatest prize",
        f"{ITEM} or KE 4",
        f"{ITEM}(2) or (3)",
        f"{ITEM}, of—\ni\nthe person:\nii\nthe partner, ignoring losses",
        "net kite income is half the net kite income, calculated under section KE 3",
        "net kite income is the average net kite income, calculated under section KE 3",
        "net kite income is the amount of losses calculated under section KE 3",
        "net kite income is the net kite income, calculated under sections KE 3 to KE 5",
        "net kite income is the net kite income, calculated under subsection (2)",
        "net kite income is the net kite income, calculated under section KE 1(5)",
        "net kite income is calculated using the formula in subsection (2)",
    ],
)
def test_a_changed_or_own_computation_stays_demanded(item):
    assert LIST_CLAUSE in draft(section(item=item))


@pytest.mark.parametrize(
    "gifts",
    [
        "gifts is the value of gifts, calculated using the formula in subsection (5)",
        "gifts is the total of the kites given away",
        "gifts is the difference between the kites made and the kites kept",
        "gifts is the number found by dividing the kites by the friends",
    ],
)
def test_an_operation_in_another_item_keeps_the_demand(gifts):
    assert LIST_CLAUSE in draft(section(before=f"{PRESCRIBED}:\naa\n{gifts}"))
    assert fr.references(f"b\n{ITEM}:\nc\n{GIFTS}:", NZ)
    assert not fr.references(f"b\n{ITEM}:\nc\n{gifts}:", NZ)


@pytest.mark.parametrize(
    "text",
    [
        section(FORMULA.replace("net kite income", "kite income")),
        section() + "Bonus\n4\nThe bonus is—\nnet kite income × 2 ÷ 52.\n",
        section(
            FORMULA.replace("net kite income", "the income"),
            "The income is calculated using the formula in section KE 3",
        ),
    ],
    ids=["named by no formula", "named by two formulas", "named by one word"],
)
def test_one_formula_must_name_the_item(text):
    assert LIST_CLAUSE in draft(text)


def test_a_bare_reference_is_no_formula():
    text = "".join(
        f"Section KE {place}\n{number}\nThe kite prize is calculated under section "
        f"KE {place}.\n"
        for number, place in [(1, 5), (2, 6)]
    )
    assert fr.references(text.splitlines()[2], NZ)
    first, second = (
        sc.SourceStructureBranch((), "formula-clause", "", part, 0, 0)
        for part in text.splitlines()[2::3]
    )
    assert fr.hint(first, (first, second), NZ) == ""


def test_an_input_for_a_longer_item_does_not_count():
    text = section(
        "(net kite income limit − net kite income − gifts) × weekly periods ÷ 52",
        before="net kite income limit is the limit that the Minister sets",
    )
    given = [dict(inputs, net_kite_income_limit=36000, prizes=7) for inputs in GIVEN]
    share = "* weekly_periods / weeks_in_year"
    right = f"(net_kite_income_limit - net_kite_income - gifts) {share}"
    wrong = f"(net_kite_income_limit - prizes - gifts) {share}"
    for formula, expected in [(right, set()), (wrong, {LIST_CLAUSE})]:
        formula = f"if person_qualifies: {formula} else: 0"
        assert draft(text, formula, given=given, constants={}) == expected


TWO_ITEMS = section(
    "(kite tax credit − credit abatement) × weekly periods ÷ 52",
    "credit abatement is the person’s Kite Start credit abatement, calculated using "
    "the formula in section KE 4",
    before="kite tax credit is the person’s kite tax credit for the entitlement period "
    "for the dependent child, calculated using the formula in section KE 3",
)


@pytest.mark.parametrize(
    "difference, expected",
    [
        ("max(0, kite_tax_credit - credit_abatement)", set()),
        ("(kite_tax_credit - gifts)", {LIST_CLAUSE}),
        ("(kite_tax_credit_before_abatement - gifts)", {LIST_CLAUSE}),
    ],
)
def test_each_item_needs_an_amount_of_its_own(difference, expected):
    given = [
        dict(
            kite_tax_credit=credit,
            kite_tax_credit_before_abatement=credit,
            credit_abatement=50,
            gifts=10,
            weekly_periods=26,
            person_qualifies=met,
        )
        for credit, met in [(900, True), (700, True), (900, False)]
    ]
    formula = (
        f"if person_qualifies: {difference} * weekly_periods / weeks_in_year else: 0"
    )
    assert draft(TWO_ITEMS, formula, given=given) == expected


@pytest.mark.parametrize("abatement", ["credit abatement", "tax abatement"])
@pytest.mark.parametrize("places", [("ke-3", "ke-4"), ("ke-4", "ke-3")])
def test_two_imports_with_a_floor(places, abatement):
    names = ["kite_tax_credit", abatement.replace(" ", "_")]
    imports = {name: (place, 900) for name, place in zip(names, places)}
    given = [
        dict(gifts=10, weekly_periods=weeks, person_qualifies=met)
        for weeks, met in [(26, True), (13, True), (26, False)]
    ]
    formula = (
        f"if person_qualifies: max(0, {' - '.join(names)}) "
        "* weekly_periods / weeks_in_year else: 0"
    )
    text = TWO_ITEMS.replace("credit abatement", abatement)
    findings = draft(text, formula, given=given, imports=imports)
    assert (LIST_CLAUSE in findings) == (places != ("ke-3", "ke-4"))


@pytest.mark.parametrize(
    "prescribed, formula",
    [
        (500, "prescribed amount − net kite income"),
        (36000, "net kite income − prescribed amount"),
    ],
)
def test_an_import_can_be_small_or_large(prescribed, formula):
    text = section(
        f"({formula}) × weekly periods ÷ 52",
        before=f"prescribed amount is ${prescribed:,}",
    )
    given = [
        dict(gifts=10, weekly_periods=weeks, person_qualifies=met)
        for weeks, met in [(26, True), (13, True), (26, False)]
    ]
    difference = formula.replace(" ", "_").replace("_−_", " - ")
    share = f"max(0, {difference}) * weekly_periods / weeks_in_year"
    findings = draft(
        text,
        f"if person_qualifies: {share} else: 0",
        given=given,
        imports={"net_kite_income": ("ke-3", 200 if prescribed == 500 else 50000)},
        constants={"prescribed_amount": prescribed},
    )
    assert LIST_CLAUSE not in findings


def test_a_label_in_brackets_opens_an_item():
    text = "(b) net kite income is the net kite income, calculated under section 45;"
    assert fr.references(text, "uk/statute/kites/12") == (
        fr.Reference("net kite income", "45", ()),
    )
    assert fr.references(text, "uk/statute/kites/45") == ()


def test_long_texts_are_read_quickly():
    start = time.perf_counter()
    for words in ("net kite income is the ", "a: b c is the net kite income, for the "):
        assert fr.references(words * 5000, NZ) == ()
    assert time.perf_counter() - start < 2
