"""A list of a formula's items that takes one of them from another section.

The provisions, modules and cases are made up, in the words of a New Zealand Act.
"""

import math
import re

import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/statute/act/public/1999/0042/section/ke-1"
ACT = "nz:statutes/act/public/1999/0042/section/"
OUTPUT = "tests/formula-branch-unwitnessed"
FORMULA_CLAUSE, LIST_CLAUSE = (OUTPUT, 2), (OUTPUT, 3)

FORMULA = "(prescribed amount − net kite income − gifts) × weekly periods ÷ 52"
ITEM = "net kite income is the net kite income, calculated using the formula in section KE 3"
PERSONS = (
    ", for a relationship period containing the entitlement period, of—\ni\n"
    "the person; or\nii\nthe person and their partner"
)
GIFTS = "gifts is the value of the kites that the person gave away"


def section(*, formula=FORMULA, item=ITEM + PERSONS, gifts=GIFTS, more=""):
    return (
        "Kite credit\n1\n"
        "A person who qualifies under section KC 3 is entitled to a kite credit equal "
        "to an amount calculated using the formula in subsection (2).\n"
        f"Formula\n2\nThe formula is—\n{formula}.\n"
        "Definition of items in formula\n3\nIn the formula,—\n"
        f"a\nprescribed amount is $36,000:\nb\n{item}:\nc\n{gifts}:\nd\n"
        "weekly periods is the number of whole weeks in the entitlement period.\n"
        + more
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
    return eval(formula, {"ceil": math.ceil}, values)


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


def test_the_example():
    # On main, the list in subsection (3) asks for a test of its own.
    assert found({"formula_amount": amount(), "kite_credit": CREDIT}) == set()
