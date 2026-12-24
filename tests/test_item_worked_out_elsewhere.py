"""An item of a printed formula that a reviewed entry says another section works out.

The provisions, modules and cases are made up, in the words of a New Zealand Act. The
wrong modules are those of the review of pull request 2890.
"""

import contextlib
import json
import math
import re

import pytest
import yaml

from axiom_encode.harness import reviewed_readings as rr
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
    for income, weeks, met in [
        (20000, 26, True),
        (9000, 13, True),
        (40000, 26, True),
        (20000, 26, False),
    ]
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
    formula = re.sub(r"#.*\n", "", formula)
    formula = re.sub(r"^if (.+?): (.+) else: (.+)$", r"(\2) if \1 else \3", formula)
    return eval(formula, {"ceil": math.ceil, "max": max, "min": min}, values)


def amount_rule(name, kind, dtype, formula, atoms):
    rule = dict(
        name=name,
        kind=kind,
        dtype=dtype,
        source="Kites Act 1999, section KE 1",
        metadata=dict(proof=dict(atoms=atoms)),
        versions=[dict(effective_from="2026-04-01", formula=formula)],
    )
    if dtype == "Money":
        rule["unit"] = "NZD"
    if kind == "derived":
        rule.update(entity="Person", period="Year")
    return rule


def build(rules, given=GIVEN, *, text=TEXT, imports=None, constants=None, answers=None):
    """A module, its cases and the publisher's marks of the text.

    ``rules`` maps each output to its formula, or to a formula and its quotes. By
    default the first one quotes subsections (2) and (3), and the last one (1).
    ``imports`` maps a name to its module and to the value for the results, and
    ``answers`` a local rule for a yes or no to its formula.
    """

    credit, printed, items = (
        re.search(pattern, text, re.DOTALL)[0]
        for pattern in (
            r"A person who.*?\.(?=\n)",
            r"The formula\b.*?\.(?=\n)",
            r"In the formula,.*?(?=;|:\nc\n)",
        )
    )
    rules = {
        name: formula if isinstance(formula, tuple) else (formula, None)
        for name, formula in rules.items()
    }
    first, last = next(iter(rules)), next(reversed(rules))
    imports, answers = imports or {}, answers or {}
    rules = {name: (formula, []) for name, formula in answers.items()} | rules
    constants = {"prescribed_amount": 36000, "weeks_in_year": 52} | (constants or {})
    read = set(re.findall(r"\w+", " ".join(formula for formula, _ in rules.values())))
    given = [{key: case[key] for key in case if key in read} for case in given]

    def quote(excerpt, kind="formula"):
        source = dict(corpus_citation_path=NZ, excerpt=excerpt)
        return dict(path="versions[0].formula", kind=kind, source=source)

    parameters = [
        amount_rule(
            name,
            "parameter",
            "Money" if name == "prescribed_amount" else "Count",
            str(value),
            [quote(words, "amount")]
            if (
                words := {
                    "prescribed_amount": PRESCRIBED,
                    "weeks_in_year": "weekly periods ÷ 52",
                }.get(name)
            )
            else [],
        )
        for name, value in constants.items()
    ]
    outputs = []
    for name, (formula, quotes) in rules.items():
        if quotes is None:
            quotes = [printed, items] * (name == first) + [credit] * (name == last)
        atoms = [quote(excerpt) for excerpt in quotes]
        for imported in imports.keys() & set(re.findall(r"\w+", formula)):
            target = f"{imports[imported][0]}#{imported}"
            proof = dict(target=target, output=imported, hash="sha256:" + "0" * 64)
            atoms.append({"path": "versions[0].formula", "kind": "import"})
            atoms[-1]["import"] = proof
        dtype = "Judgment" if name in answers else "Money"
        outputs.append(amount_rule(name, "derived", dtype, formula, atoms))
    module = dict(
        format="rulespec/v1",
        module=dict(source_verification=dict(corpus_citation_path=NZ)),
        units=[dict(name="NZD", kind="currency", minor_units=2)],
        imports=[f"{place}#{name}" for name, (place, _) in imports.items()],
        inputs=[
            dict(name=key, entity="Person", period="Year", dtype="Judgment")
            if isinstance(value, bool)
            else dict(name=key, entity="Person", period="Year", dtype="Count")
            if key == "weekly_periods" or isinstance(value, str)
            else dict(
                name=key, entity="Person", period="Year", dtype="Money", unit="NZD"
            )
            for key, value in given[0].items()
        ],
        rules=[*parameters, *outputs],
    )
    cases = []
    for number, inputs in enumerate(given):
        values = (
            constants | inputs | {name: value for name, (_, value) in imports.items()}
        )
        while missing := [name for name in rules if name not in values]:
            for name in missing:
                with contextlib.suppress(NameError):
                    values[name] = work_out(rules[name][0], values)
        cases.append(
            dict(
                name=f"case {number}",
                period=dict(
                    period_kind="tax_year", start="2026-04-01", end="2027-03-31"
                ),
                input={f"{ACT}ke-1#input.{key}": inputs[key] for key in inputs},
                output={
                    f"{ACT}ke-1#{name}": ["not_holds", "holds"][values[name]]
                    if name in answers
                    else values[name]
                    for name in rules
                },
            )
        )
    marks = sorted(
        [match.start(), match.end(), kind]
        for kind, pattern in [
            ("label", r"(?m)^(?:\d+|[a-z]|ii)(?=\n)"),
            ("citation", r"sections? K[CE] \d"),
        ]
        for match in re.finditer(pattern, text)
    )
    return yaml.safe_dump(module, allow_unicode=True, sort_keys=False), cases, marks


def analyse(*arguments, text=TEXT, **options):
    return check(*build(*arguments, text=text, **options), text=text)


def check(module, cases, marks, text=TEXT):
    return sc.analyze_complete_source_unit(
        module,
        text,
        corpus_citation_path=NZ,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(marks, body=text, citation_path=NZ),
    ).issues


def named(issues):
    """The check and the clause of each finding."""

    return {
        (
            str(getattr(issue, "check", None)).removeprefix("complete-source-unit:"),
            int(clause[1])
            if (clause := re.search(r"formula clause (\d+)", issue))
            else None,
        )
        for issue in issues
    }


def found(*arguments, **options):
    return named(analyse(*arguments, **options))


KE3 = NZ.replace("ke-1", "ke-3")


def quotes_of(text):
    """The words of the list up to the item, and those of the printed formula."""
    patterns = r"In the formula,.*?KE 3", r"The formula is.*?52\."
    return [re.search(pattern, text, re.DOTALL)[0] for pattern in patterns]


WORDS = [["net", "kite", "income"]]


def entry(text=TEXT, phrase=ITEM, **change):
    return (
        dict(
            citation_path=NZ,
            source_text_sha256=rr.text_sha256(text.strip()),
            physical_start=text.index(phrase),
            text=phrase,
            reading="worked_out_elsewhere",
            operand_words=WORDS,
            worked_out_in=KE3,
            reason="Synthetic",
            not_examined=["meaning"],
            reviewer_must_verify=["meaning"],
            author="A",
            reviewer="Model B",
            reviewed_at="2026-01-01",
            review_evidence="docs/validator-checks.md",
        )
        | change
    )


@pytest.fixture
def findings(monkeypatch):
    """The findings of a module with a rule for the formula and one for the credit."""

    def analyse_with(rules=None, *, text=TEXT, row="", formula=None, **options):
        rows = [entry(text)] if row == "" else [row] if row else []
        raw = "\n".join(map(json.dumps, rows))
        monkeypatch.setattr(rr, "load", lambda: rr.parse(raw))
        rules = rules or {"formula_amount": formula or amount(), "kite_credit": CREDIT}
        return analyse(rules, text=text, **options)

    return analyse_with


@pytest.fixture
def dropped(monkeypatch):
    """Whether each run dropped a clause: today's check can take one case for another."""
    runs = []
    settle = rr.without_items

    def spy(*arguments):
        clauses = settle(*arguments)
        runs.append(len(clauses) < len(arguments[5]))
        return clauses

    monkeypatch.setattr(rr, "without_items", spy)
    return runs


def test_an_entry_drops_the_demand_of_the_list_alone(findings):
    assert named(findings(row=None)) == {LIST_CLAUSE}
    assert named(findings()) == set()
    # The credit and the formula keep their demands.
    one = GIVEN[3:]
    assert named(findings(given=one, row=None)) == {(OUTPUT, 1), LIST_CLAUSE}
    assert named(findings(given=one)) == {(OUTPUT, 1)}
    swapped = {
        "formula_amount": amount("prescribed_amount + net_kite_income + gifts"),
        "kite_credit": CREDIT,
    }
    assert FORMULA_CLAUSE in named(findings(swapped))


def test_an_import_from_the_cited_section_is_the_item(findings):
    formula = amount(low="gifts")
    given = [{k: v for k, v in c.items() if k != "net_kite_income"} for c in GIVEN]
    given = [given[0], given[1], given[3]]
    for place, passes in [
        ("ke-3", True),
        ("ke-3/3", True),
        ("ke-4", False),
        ("ke-31", False),
        ("ke-1", False),
    ]:
        imports = {"net_kite_income": (ACT + place, 20000)}
        found = named(findings(formula=formula, given=given, imports=imports))
        assert (LIST_CLAUSE not in found) is passes, place


@pytest.mark.parametrize("place,passes", [("2", True), ("2/a", True), ("3", False)])
def test_an_import_from_another_subsection_is_not_the_item(findings, place, passes):
    """The review: an import from KE 3(3) passed for a reference to KE 3(2)."""
    text = section(item=ITEM + "(2)" + PERSONS)
    row = entry(text, ITEM + "(2)", worked_out_in=KE3 + "/2")
    given = [{k: v for k, v in c.items() if k != "net_kite_income"} for c in GIVEN]
    imports = {"net_kite_income": (f"{ACT}ke-3/{place}", 20000)}
    found = findings(
        text=text,
        row=row,
        formula=amount(low="gifts"),
        given=[given[0], given[1], given[3]],
        imports=imports,
    )
    assert (LIST_CLAUSE not in named(found)) is passes


OTHERS = dict(net_income=300, net_kite_income_of_partner=50000, top_income=150, bonus=0)


@pytest.mark.parametrize(
    "rest",
    [
        "prescribed_amount - gifts",
        "prescribed_amount - gifts - weeks_in_year",
        "prescribed_amount - gifts - net_kite_income_assumed",
        "prescribed_amount - gifts - net_income",
        "prescribed_amount - gifts - net_kite_income * 0",
        "prescribed_amount - gifts - min(net_kite_income, top_income)",
    ],
    ids=[
        "left out",
        "another number",
        "a made-up constant",
        "an input with another name",
        "no effect",
        "limited",
    ],
)
def test_a_formula_without_the_item_stays_refused(findings, rest):
    constants = {"net_kite_income_assumed": 20000} if "assumed" in rest else {}
    found = findings(
        formula=amount(rest),
        given=[inputs | OTHERS for inputs in GIVEN],
        constants=constants,
    )
    assert LIST_CLAUSE in named(found)
    assert "is worked out in" in str(found)


def test_a_rule_that_only_repeats_the_item_does_not_count(findings):
    """One rule quotes the item, and the rule for the formula leaves it out."""
    listed, printed = quotes_of(TEXT)
    rules = {
        "kite_income": ("net_kite_income", [listed]),
        "formula_amount": (amount("prescribed_amount - gifts"), [printed]),
        "kite_credit": CREDIT,
    }
    assert LIST_CLAUSE in named(findings(rules))
    rules["formula_amount"] = (
        amount("prescribed_amount - kite_income - gifts"),
        [printed],
    )
    assert LIST_CLAUSE not in named(findings(rules))


def test_a_second_rule_for_the_formula_must_use_the_item(findings, dropped):
    listed, printed = quotes_of(TEXT)
    share = "weekly_periods / weeks_in_year"
    left = "prescribed_amount - net_kite_income - gifts"
    for second, formula in [
        ("(prescribed_amount - gifts) * " + share, amount()),
        # A comment doesn't read it.
        (
            "(prescribed_amount - gifts) * " + share,
            f"# Not second_amount.\n{amount()}",
        ),
        # A helper for the formula that quotes it too.
        (share, f"({left}) * second_amount"),
    ]:
        rules = {
            "second_amount": (second, [printed]),
            "formula_amount": (formula, [printed, listed]),
            "kite_credit": CREDIT,
        }
        findings(rules)
    assert dropped == [False, False, True]


def test_each_version_of_the_rule_uses_the_item(findings, monkeypatch):
    module, cases, marks = build(
        {"formula_amount": amount(), "kite_credit": CREDIT}, GIVEN
    )
    raw = json.dumps(entry())
    monkeypatch.setattr(rr, "load", lambda: rr.parse(raw))
    payload = yaml.safe_load(module)
    rule = next(r for r in payload["rules"] if r["name"] == "formula_amount")
    first = rule["versions"][0]
    rule["versions"] = [
        dict(first, effective_to="2027-03-31"),
        dict(first, effective_from="2027-04-01", formula="prescribed_amount - gifts"),
    ]
    atoms = rule["metadata"]["proof"]["atoms"]
    atoms += [dict(atom, path="versions[1].formula") for atom in atoms]
    assert LIST_CLAUSE in named(check(yaml.safe_dump(payload), cases, marks))


@pytest.mark.parametrize(
    "tail",
    [
        # One for each way that the check reads an operation.
        ", less $500",
        ", plus the gifts",
        ", rounded up to a dollar",
        ", after deducting gifts",
        ", times two",
        ", or $500 if greater",
        ", for the year, multiplied by 2",
        " unless the person has a partner",
        # The reference goes on, or is to another law.
        " of the Prizes Act",
        "(2)",
        "B",
        ".5",
    ],
)
def test_words_after_the_item_keep_the_demand(findings, tail):
    text = section(item=ITEM + tail)
    assert LIST_CLAUSE in named(findings(text=text, row=None))
    assert LIST_CLAUSE in named(findings(text=text))


@pytest.mark.parametrize(
    "after",
    [
        # The review: another item has a condition of its own.
        "gifts is the value of the kites unless the person has a partner, in which case"
        " it is the value of the prizes",
        "gifts is zero",
        "gifts is the gifts, worked out under section KE 4",
        "gifts is the amount given by the formula in section KE 4",
        "gifts is the value of the kites where the person has a partner",
        "gifts is the value of the kites, to the nearest dollar",
        "gifts is the value of the kites, ignoring cents",
        "gifts is the average value of the kites",
        # A number on a line of its own is no new subsection inside a sentence.
        "gifts is the value of—\n1\nthe kites unless the person has a partner",
    ],
)
def test_another_item_keeps_the_demand_of_the_list(findings, after):
    assert LIST_CLAUSE in named(findings(text=section(after=after)))


@pytest.mark.parametrize(
    "after",
    [
        "gifts is the value of the kites multiplied by 2",
        "gifts is the gifts, calculated using the formula in section KE 4",
        "gifts is the gifts, calculated using the formula in subsection (2)",
    ],
)
def test_another_item_that_is_a_formula_clause_keeps_its_own_demand(findings, after):
    text = section(after=after)
    today = named(findings(text=text, row=None))
    assert today > {LIST_CLAUSE}
    assert named(findings(text=text)) == today - {LIST_CLAUSE}


def test_the_printed_formula_names_the_item(findings, dropped):
    findings()
    findings(text=section(formula=FORMULA.replace("net kite income", "income")))
    assert dropped == [True, False]


def test_a_rule_for_another_item_may_quote_the_list(findings):
    listed, printed = quotes_of(TEXT)
    rules = {
        "income_limit": ("prescribed_amount", [listed]),
        "formula_amount": (amount(low="gifts"), [printed]),
        "kite_credit": CREDIT,
    }
    assert LIST_CLAUSE not in named(findings(rules))


def test_an_entry_of_another_kind_keeps_its_own_way(findings, monkeypatch):
    other = entry(phrase="weekly periods", reading="names_a_class")
    del other["worked_out_in"]
    rows = "\n".join(map(json.dumps, (entry(), other)))
    monkeypatch.setattr(rr, "load", lambda: rr.parse(rows))
    for items, reading in [(False, "names_a_class"), (True, "worked_out_elsewhere")]:
        found = rr.lookup(NZ, TEXT.strip(), items=items)
        assert [row["reading"] for row in found] == [reading]


def test_words_in_front_of_the_item_keep_the_demand(findings):
    for before, passes in [("", True), ("any ", False), ("for a trust, ", False)]:
        text = section(item=before + ITEM + PERSONS)
        assert (LIST_CLAUSE not in named(findings(text=text))) is passes, before


def test_conditions_of_the_next_subsection_are_not_the_list(findings):
    later = "Later\n4\nThe credit is paid unless the person has a partner.\n"
    assert LIST_CLAUSE not in named(findings(text=TEXT + later))


@pytest.mark.parametrize(
    "change",
    [
        dict(worked_out_in=NZ.replace("ke-1", "ke-4")),
        dict(worked_out_in=KE3 + "/2"),
        dict(worked_out_in=KE3.replace("0042", "0043")),
        dict(worked_out_in=""),
        dict(worked_out_in="ke-3"),
        dict(worked_out_in=KE3.replace("ke-3", "KE 3")),
        dict(worked_out_in=[KE3]),
        dict(operand_words=[["kite", "income"]]),
        dict(operand_words=[["gifts", "gifts"]]),
        dict(citation_path=KE3 + "/1"),
        dict(reviewer="a"),
        *(
            dict(text=text)
            for text in (
                "calculated using the formula in section KE 3",
                ITEM + PERSONS,
                ITEM + ", less $500",
                ITEM.replace("is the", "is half the"),
                ITEM.replace("is the", "is not the"),
                ITEM.replace("the net kite", "the gross kite"),
                ITEM.replace("section", "subsection"),
                ITEM + " and section KE 4",
            )
        ),
    ],
)
def test_an_entry_names_one_item_and_its_section(change):
    assert rr.parse(json.dumps(entry()))
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry() | change))


def test_an_entry_binds_one_text_and_a_module_makes_none(findings, monkeypatch):
    changed = TEXT.replace("whole weeks", "full weeks")
    assert LIST_CLAUSE in named(findings(text=changed, row=entry()))
    module, cases, marks = build(
        {"formula_amount": amount(), "kite_credit": CREDIT}, GIVEN
    )
    monkeypatch.setattr(rr, "load", lambda: ())
    payload = yaml.safe_load(module) | {"reviewed_readings": [entry()]}
    assert LIST_CLAUSE in named(check(yaml.safe_dump(payload), cases, marks))


PARTNERS = [g | {"has_partner": n % 2 == 0} for n, g in enumerate(GIVEN)]


@pytest.mark.parametrize(
    "helper,rest",
    [
        (
            "if has_partner: prescribed_amount - gifts else: "
            "prescribed_amount - net_kite_income - gifts",
            "used",
        ),
        (
            "if has_partner: 0 else: net_kite_income",
            "prescribed_amount - used - gifts",
        ),
        (
            "if weekly_periods < weekly_limit: net_kite_income else: 0",
            "prescribed_amount - used - gifts",
        ),
    ],
)
def test_a_rule_uses_the_item_in_every_case_that_gives_an_amount(
    findings, helper, rest
):
    """A second review: the rule left the item out for some people, in its own cases."""
    rules = {
        "used": (helper, []),
        "formula_amount": (amount(rest), quotes_of(TEXT)),
        "kite_credit": CREDIT,
    }
    constants = {"weekly_limit": 20} if "limit" in helper else {}
    found = findings(rules, given=PARTNERS, constants=constants)
    assert LIST_CLAUSE in named(found)


def test_a_rule_that_gives_some_people_nothing_uses_the_item(findings):
    formula = (
        "if person_qualifies: "
        + amount()[len("if net_kite_income < prescribed_amount: ") :]
    )
    assert LIST_CLAUSE not in named(
        findings(formula=formula, given=GIVEN[:2] + GIVEN[3:])
    )


SHARE = "* weekly_periods / weeks_in_year"
RIGHT = f"(prescribed_amount - net_kite_income - gifts) {SHARE}"


@pytest.mark.parametrize("free", [1000, 8000])
@pytest.mark.parametrize(
    "helper,formula",
    [
        *(
            (helper, amount("prescribed_amount - used - gifts"))
            for helper in (
                "if net_kite_income > free: 0 else: net_kite_income",
                "if net_kite_income > free: gifts else: net_kite_income",
            )
        ),
        (
            "gifts",
            f"if net_kite_income < free: {RIGHT} else: "
            f"(prescribed_amount - used) {SHARE}",
        ),
    ],
)
def test_a_rule_uses_the_item_at_the_amount_of_each_case(
    findings, free, helper, formula
):
    """A third review: the rule used the item below an amount that no case is under."""
    rules = {
        "used": (helper, []),
        "formula_amount": (formula, quotes_of(TEXT)),
        "kite_credit": CREDIT,
    }
    given = GIVEN[:2] + GIVEN[3:]
    assert LIST_CLAUSE in named(findings(rules, given=given, constants={"free": free}))


@pytest.mark.parametrize("partner", [0, 1])
def test_a_case_that_cannot_be_worked_out_is_no_case_without_an_amount(
    findings, partner
):
    """The rule takes the amount of KE 4 in place of the item, for one person."""
    rules = {
        "used": ("if has_partner: other_income else: net_kite_income", []),
        "formula_amount": (
            amount("prescribed_amount - used - gifts"),
            quotes_of(TEXT),
        ),
        "kite_credit": CREDIT,
    }
    given = [g | {"has_partner": n == partner} for n, g in enumerate(GIVEN)]
    imports = {"other_income": (ACT + "ke-4", 500)}
    assert LIST_CLAUSE in named(findings(rules, given=given, imports=imports))


def test_a_case_with_an_amount_at_its_own_income_alone_uses_the_item(findings, dropped):
    rules = {
        "used": ("if net_kite_income > free: prescribed_amount - gifts else: 0", []),
        "formula_amount": (
            f"if has_partner: used else: {RIGHT}",
            quotes_of(TEXT),
        ),
        "kite_credit": CREDIT,
    }
    findings(rules, given=PARTNERS, constants={"free": 5000})
    assert dropped == [False]


def test_a_limit_on_an_imported_item_stays_refused(findings):
    given = [{k: v for k, v in g.items() if k != "net_kite_income"} for g in GIVEN]
    found = findings(
        formula=amount(
            "prescribed_amount - min(net_kite_income, limit) - gifts", "gifts"
        ),
        given=[given[0], given[1], given[3]],
        imports={"net_kite_income": (ACT + "ke-3", 20000)},
        constants={"limit": 200},
    )
    assert LIST_CLAUSE in named(found)


@pytest.mark.parametrize("free", [20000, 19900, 19700])
@pytest.mark.parametrize("other", ["0", "gifts"])
def test_a_case_at_a_limit_uses_the_item(findings, free, other):
    """A fourth review: a step down from the case's amount left the wrong branch."""
    rules = {
        "used": (f"if net_kite_income < free: net_kite_income else: {other}", []),
        "formula_amount": (
            amount("prescribed_amount - used - gifts"),
            quotes_of(TEXT),
        ),
        "kite_credit": CREDIT,
    }
    given = GIVEN[:2] + GIVEN[3:]
    found = findings(rules, given=given, constants={"free": free})
    assert LIST_CLAUSE in named(found)


def test_a_case_just_below_a_limit_uses_the_item(findings):
    """The other way round: a step up leaves the wrong branch, and a step down doesn't."""
    wrong = "net_kite_income > low and net_kite_income <= free"
    rules = {
        "used": (f"if {wrong}: gifts else: net_kite_income", []),
        "formula_amount": (
            amount("prescribed_amount - used - gifts"),
            quotes_of(TEXT),
        ),
        "kite_credit": CREDIT,
    }
    given = GIVEN[:2] + GIVEN[3:]
    found = findings(rules, given=given, constants={"low": 15000, "free": 20000})
    assert LIST_CLAUSE in named(found)


@pytest.mark.parametrize("chosen", ["before", "max(before, formula_amount)"])
def test_a_quoting_rule_without_the_item_is_not_what_gets_paid(findings, chosen):
    """The good rule reads the wrong one as a guard, and a third rule pays that one."""
    listed, printed = quotes_of(TEXT)
    rules = {
        "before": (f"(prescribed_amount - gifts) {SHARE}", [printed]),
        "formula_amount": (
            f"if before > net_kite_income: {RIGHT} else: 0",
            [printed, listed],
        ),
        "chosen": (chosen, []),
        "kite_credit": "if person_qualifies: chosen else: 0",
    }
    assert LIST_CLAUSE in named(findings(rules))


@pytest.mark.parametrize(
    "income", [0, 0.5, 1, 20, 35900, 35990, 36000, 36100, 36500, 36900, -100]
)
def test_a_right_module_can_have_a_case_with_any_income(findings, income):
    given = [*GIVEN, GIVEN[0] | {"net_kite_income": income}]
    assert LIST_CLAUSE not in named(findings(given=given))


def test_a_small_income_can_be_rounded_to_the_cent(findings):
    """One percent of $20, for one week of 52, is less than half a cent."""
    findings()
    given = [*GIVEN, GIVEN[0] | {"net_kite_income": 20, "weekly_periods": 1}]
    rules = {"formula_amount": amount(), "kite_credit": CREDIT}
    module, cases, marks = build(rules, given)
    payload = yaml.safe_load(module)
    for rule in payload["rules"]:
        if rule["name"] == "formula_amount":
            rule["rounding"] = "half_up"
    for case in cases:
        case["output"] = {k: round(v, 2) for k, v in case["output"].items()}
    found = check(yaml.safe_dump(payload, sort_keys=False), cases, marks)
    assert LIST_CLAUSE not in named(found)


def test_a_loss_can_count_as_no_income(findings):
    formula = amount("prescribed_amount - max(net_kite_income, 0) - gifts")
    given = [*GIVEN, GIVEN[0] | {"net_kite_income": 0}]
    assert LIST_CLAUSE not in named(findings(formula=formula, given=given))


def test_a_helper_can_pick_whose_item_it_is(findings, dropped):
    pick = "if has_partner: net_kite_income_of_couple else: net_kite_income_of_person"
    rules = {
        "picked": (pick, []),
        "formula_amount": (
            f"(prescribed_amount - picked - gifts) {SHARE}",
            quotes_of(TEXT),
        ),
        "kite_credit": CREDIT,
    }
    findings(rules, given=EITHER_INCOME)
    assert dropped == [True]


def test_a_low_item_is_used_in_every_case(findings, dropped):
    """For a partner the rule uses the item only above an amount."""
    rules = {
        "used": (
            "if has_partner and net_kite_income < free: gifts else: net_kite_income",
            [],
        ),
        "formula_amount": (
            amount("prescribed_amount - used - gifts"),
            quotes_of(TEXT),
        ),
        "kite_credit": CREDIT,
    }
    findings(rules, given=PARTNERS, constants={"free": 5000})
    assert dropped == [False]


def test_a_case_from_before_the_rule_says_nothing(findings):
    findings()
    module, cases, marks = build({"formula_amount": amount(), "kite_credit": CREDIT})
    period = dict(period_kind="tax_year", start="2020-04-01", end="2021-03-31")
    cases.append(cases[0] | dict(name="early", period=period, output={}))
    assert LIST_CLAUSE not in named(check(module, cases, marks))


def test_a_case_without_any_of_the_item_counts(findings):
    given = [GIVEN[0] | {"net_kite_income": 0}, *GIVEN]
    assert LIST_CLAUSE not in named(findings(given=given))


def test_a_printed_formula_without_a_rule_takes_nothing():
    assert not rr.takes_the_item(set(), {}, [], {"net_kite_income"}, {})


def test_a_rule_that_takes_only_the_higher_part_of_the_item_stays_refused(findings):
    formula = amount("prescribed_amount - max(net_kite_income - free, 0) - gifts")
    found = findings(formula=formula, constants={"free": 200})
    assert LIST_CLAUSE in named(found)


def test_a_longer_item_does_not_stand_in_for_this_one(findings, dropped):
    partner = "net kite income of partner"
    text = section(
        formula=FORMULA.replace("gifts", partner),
        after=f"{partner} is the income of the partner",
    )
    given = [g | {"net_kite_income_of_partner": 500} for g in GIVEN]
    left = "prescribed_amount - net_kite_income_of_partner"
    for rest in (left, left + " - net_kite_income"):
        findings(
            text=text, given=given, formula=amount(rest, "net_kite_income_of_partner")
        )
    # The formula prints only a longer name.
    for longer in ("foreign net kite income", "net kite income abroad"):
        findings(text=section(formula=FORMULA.replace("net kite income", longer)))
    assert dropped == [False, True, False, False]


@pytest.mark.parametrize("more", [{}, {"input": None}])
def test_a_case_without_inputs_shows_nothing(findings, more):
    findings()
    module, cases, marks = build({"formula_amount": amount(), "kite_credit": CREDIT})
    cases.append(dict(name="extra", period=cases[0]["period"], output={}) | more)
    assert LIST_CLAUSE not in named(check(module, cases, marks))


def test_a_section_number_can_end_in_a_small_letter():
    row = entry() | dict(
        citation_path="us/statute/42/21",
        worked_out_in="us/statute/42/1396a/a/10",
        text="net kite income is the amount, computed under section 1396a(a)(10)",
    )
    assert rr.parse(json.dumps(row))


# Wrong modules of the review that the entry lets through. No check of a case can tell:
# each case asserts what its rule gives. The reviewer of a module has to see them.
@pytest.mark.parametrize(
    "helper,first",
    [
        ("gifts + gifts", 7989.5),
        ("gifts - gifts", 8000),
        ("ceil(gifts)", 7994.5),
        ("min(gifts, weeks_in_year)", 7994.75),
    ],
)
def test_known_gap_an_error_in_another_item(findings, helper, first):
    rules = {
        "formula_amount": amount().replace("gifts", "eligible_gifts"),
        "eligible_gifts": (helper, [GIFTS]),
        "kite_credit": CREDIT,
    }
    given = [inputs | {"gifts": 10.5} for inputs in GIVEN]
    assert build(rules, given)[1][0]["output"][f"{ACT}ke-1#kite_credit"] == first
    assert named(findings(rules, given=given, row=None)) == {LIST_CLAUSE}
    assert named(findings(rules, given=given)) == set()


@pytest.mark.parametrize(
    "rest",
    [
        "prescribed_amount - net_kite_income - net_kite_income - gifts",
        "prescribed_amount - ceil(net_kite_income) - gifts",
        "prescribed_amount - net_kite_income",
    ],
    ids=["the item twice", "the item rounded", "another item left out"],
)
def test_known_gap_an_error_in_the_formula(findings, rest):
    assert named(findings(formula=amount(rest))) == set()


@pytest.mark.parametrize(
    "name", ["prior_year_net_kite_income", "net_kite_income_limit"]
)
def test_known_gap_a_name_that_says_more(findings, name):
    given = [inputs | {name: inputs["net_kite_income"]} for inputs in GIVEN]
    formula = amount().replace("net_kite_income", name)
    assert named(findings(formula=formula, given=given)) == set()


@pytest.mark.parametrize(
    "low",
    [
        "net_kite_income < -prescribed_amount",
        "net_kite_income < gifts and weekly_periods + weekly_periods < weeks_in_year",
    ],
)
def test_known_gap_a_wrong_branch_that_no_case_reaches(findings, low):
    share = "(prescribed_amount - net_kite_income - gifts) * weekly_periods"
    formula = f"if {low}: 0 else: {share} / weeks_in_year"
    given = [GIVEN[0], GIVEN[3]]
    assert named(findings(formula=formula, given=given)) == set()


def test_known_gap_a_wrong_zero(findings):
    """It looks like an income above the limit."""
    formula = f"if has_partner: 0 else: {RIGHT}"
    assert named(findings(formula=formula, given=PARTNERS)) == set()


def test_known_gap_a_limit_on_an_imported_item(findings):
    """No case says what the other section gives."""
    given = [{k: v for k, v in g.items() if k != "net_kite_income"} for g in GIVEN]
    rest = "prescribed_amount - min(net_kite_income, limit) - gifts"
    found = findings(
        formula=amount(rest, "gifts"),
        given=[given[0], given[1], given[3]],
        imports={"net_kite_income": (ACT + "ke-3", 20000)},
        constants={"limit": 5000},
    )
    assert named(found) == set()
