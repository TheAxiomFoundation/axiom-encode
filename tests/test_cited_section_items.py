"""An item of a formula that another section of the Act works out (#2881).

The Act, the modules and the cases are made up, and the amounts worked out by hand.
"""

import ast
import hashlib
import re
from decimal import Decimal
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.cited_section_items import (
    cited_items,
    gives_the_printed_formula,
)
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.publisher_spans import parse_publisher_spans

ACT = "nz/statute/act/public/1999/0042/section/"
MODULES = "nz:statutes/act/public/1999/0042/section/"
OWN = f"{ACT}ke-1"
PRINTED = "(prescribed amount − net income − gifts) × weekly periods ÷ 52"
ITEM = "net income is the net income, calculated using the formula in section KE 3"
GIFTS = "gifts is the value of the kites that the person gave away"
# The formulas below have a letter for each name, and N is the import. It is 6,000, the
# gifts are 10 and the weeks 26: (36,000 − 6,000 − 10) × 26 ÷ 52 = 14,995.
NAMES = {
    "P": "prescribed_amount",
    "N": "family_net_income",
    "G": "gifts",
    "W": "kite_credit_weekly_periods",
    "Y": "weeks_in_year",
}
RIGHT = "(P - N - G) * W / Y"
WITHOUT = "(P - G) * W / Y"
KE_3 = {"family_net_income": "wages_part + benefits", "wages_part": "wages"}
FROM_KE_3 = (("ke-3", NAMES["N"]),)


def _text(printed=PRINTED, item=ITEM, gifts=GIFTS):
    lead = "1\nThe kite credit for a year is calculated using the formula—\n"
    items = f"a\nprescribed amount is $36,000:\nb\n{item}:\nc\n{gifts}:\nd\n"
    weeks = "weekly periods is the number of whole weeks in the year."
    return f"{lead}{printed}.\n", f"In the formula,—\n{items}{weeks}"


def _read(clause=None, citation=OWN, more="", **words):
    """What the list says, in a section that goes on with ``more``."""
    formula, items = _text(**words)
    return cited_items(clause or items, citation, formula + items + more)


def _rule(name, formula, words=(), section="ke-1", dtype="Money", kind="derived"):
    atoms = [
        {
            **{"path": "versions[0].formula", "kind": "formula"},
            "source": {"corpus_citation_path": ACT + section, "excerpt": excerpt},
        }
        for excerpt in words
    ]
    about = {"entity": "Person", "period": "Year"} if kind == "derived" else {}
    formula = re.sub(r"\b[PNGWY]\b", lambda letter: NAMES[letter[0]], formula)
    return {
        **{"name": name, "kind": kind, **about, "dtype": dtype},
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": "2026-04-01", "formula": formula}],
    }


def _exports(imports, provider=KE_3):
    """The imports, each from the made-up module of a section."""
    refs = {name: f"{MODULES}{section}#{name}" for section, name in imports}
    exports = []
    for section, name in imports:
        rules = [_rule(n, formula, (), section) for n, formula in provider.items()]
        content = yaml.safe_dump({"format": "rulespec/v1", "rules": rules})
        digest = hashlib.sha256(content.encode()).hexdigest()
        place = (refs[name], refs[name], name, f"/{section}.yaml", "nz", digest)
        exports.append(ResolvedImportedExport(*place, content, (*refs.values(),)))
    return refs, exports


def _asked(rules, *cases, imports=FROM_KE_3, **words):
    """The findings that no case shows a clause.

    ``rules`` gives each output its formula and its result. A case has the facts beside
    the gifts and the weeks, and the results that differ.
    """
    formula, items = _text(**words)
    refs, exports = _exports(imports)
    declared = [
        _rule("prescribed_amount", "36000", (items,), kind="parameter"),
        _rule("weeks_in_year", "52", (PRINTED,), dtype="Count", kind="parameter"),
        *(_rule(name, text, (formula, items)) for name, (text, _) in rules.items()),
    ]
    for rule in declared:
        read = sc._formula_read_names(rule["versions"][0]["formula"])
        for name in refs.keys() & read:
            link = {"target": refs[name], "output": name, "hash": "sha256:" + "0" * 64}
            atom = {"path": "versions[0].formula", "kind": "import", "import": link}
            rule["metadata"]["proof"]["atoms"].append(atom)
    results = {name: result for name, (_, result) in rules.items()}
    shown = [
        ({"gifts": 10, NAMES["W"]: 26} | facts, results | other)
        for facts, other in cases or [({}, {})]
    ]
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": OWN}},
        "imports": [*refs.values()],
        "inputs": [
            {"name": name, "entity": "Person", "dtype": "Money"} for name in shown[0][0]
        ],
        "rules": declared,
    }
    text = f"{formula}2\n{items}"
    labels = re.finditer(r"^(?:\d|[a-z])$", text, re.MULTILINE)
    marks = [[label.start(), label.end(), "label"] for label in labels]
    year = {"period_kind": "tax_year", "start": "2026-04-01", "end": "2027-03-31"}
    own = f"{MODULES}ke-1#"
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        text,
        corpus_citation_path=OWN,
        test_cases=[
            {
                "period": year,
                "input": {f"{own}input.{name}": value for name, value in facts.items()},
                "output": {own + n: v for n, v in results.items() if v is not None},
            }
            for facts, results in shown
        ],
        imported_export_bindings=exports,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(marks, body=text, citation_path=OWN),
    ).issues
    check = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    return [issue for issue in issues if getattr(issue, "check", None) == check]


@pytest.mark.parametrize(
    ("credit", "result", "met"),
    [
        (RIGHT, 14995, True),
        (f"max(0, {RIGHT})", 14995, True),
        ("W * (P - N - G) / Y", 14995, True),
        # The item is left out, times zero, or only in a condition.
        (WITHOUT, 17995, False),
        ("(P - N * 0 - G) * W / Y", 17995, False),
        (f"if N > 0: {WITHOUT} else: 0", 17995, False),
        # It is there twice, added, outside the brackets, or for another name.
        ("(P - N - N - G) * W / Y", 11995, False),
        ("(P + N - G) * W / Y", 20995, False),
        ("(P - G) * W / Y - N", 11995, False),
        ("(P - W - G) * N / Y", 4149692.31, False),
        ("(N - P - G) * W / Y", -15005, False),
        # Another name is left out, for another one, or not a printed one.
        ("(P - N) * W / Y", 15000, False),
        ("(G - N - P) * W / Y", -20995, False),
        ("(P - N - W) * G / Y", 5764.23, False),
        ("(P - N - Y) * W / Y", 14974, False),
        ("(P - N - G) * Y / W", 59980, False),
        # A step that isn't printed.
        (f"{RIGHT} + 1", 14996, False),
        (f"{RIGHT} + N", 20995, False),
        (f"{RIGHT} * G / G", 14995, False),
        (f"min(0, {RIGHT})", 0, False),
        (f"max(N, {RIGHT})", 14995, False),
        (f"max(Y, {RIGHT})", 14995, False),
        (f"ceil({RIGHT})", 14995, False),
        # No case gives the amount.
        (RIGHT, None, False),
    ],
)
def test_one_case_of_the_printed_formula_with_the_import_is_enough(credit, result, met):
    found = _asked({"credit": (credit, result)})
    assert met == (not found)
    if not met:
        assert "In the formula,—" in found[-1].evidence
        assert f"Import its amount (`{MODULES}ke-3#net_income`;" in found[-1]


def test_any_other_module_is_asked_for_what_it_was():
    """An input for the item: one case is too few, and a second one shows the list."""
    facts, more = {NAMES["N"]: 6000}, {NAMES["N"]: 6000, "gifts": 4}
    rules = {"credit": (RIGHT, 14995)}
    assert _asked(rules, (facts, {}), imports=())
    assert not _asked(rules, (facts, {}), (more, {"credit": 14998}), imports=())


@pytest.mark.parametrize(
    ("words", "read"),
    [
        (
            {
                "item": f"{ITEM}, for a relationship period containing the year, of— i the person"
            },
            True,
        ),
        ({"item": f"{ITEM} (Family scheme income) of the person"}, True),
        (
            {
                "item": "net income means the amount of the net income computed under section KE 3"
            },
            True,
        ),
        (
            {"item": f"{ITEM}, for the tax year", "gifts": "gifts are what she gave"},
            True,
        ),
        *(
            ({"item": f"{ITEM}{more}"}, False)
            for more in (
                ", less $500",
                ", if she asks",
                ", or nil",
                "(2)",
                " or KE 4",
                " , KE 4",
                " or section KE 4",
                " of the Tax Act 1994",
                " of Part 52 of the Tax Act",
                ", to a ceiling of $5,000",
                ", at 40 cents in the dollar",
                ", in proportion to the days",
                ", adjusted under section KE 4",
                " for a person and under section KE 4 for a couple",
                ", rounded down",
            )
        ),
        ({"item": ITEM.replace("KE 3", "KE 1")}, False),
        ({"item": ITEM.replace("the net income", "half the net income")}, False),
        ({"item": "a sum calculated under section KE 3 gives net income"}, False),
        *(
            ({"gifts": f"gifts {text}"}, False)
            for text in (
                "is the gifts, calculated using the formula in section KE 3",
                "is the value of the kites, at 40 cents in the dollar",
                "is the difference between the kites and the balls",
                "is the value of the kites after deducting the balls",
                "is one-third of the value of the kites",
                "is the value of the kites, but no more than their price",
                "is the value of the kites when the person gave them",
                "of kites are the value of the kites",
            )
        ),
        # The section prints another step or a limit, before, behind or below the formula.
        ({"printed": f"{PRINTED}; and the result is halved"}, False),
        ({"printed": f"{PRINTED}. The result is halved"}, False),
        ({"printed": f"{PRINTED}.\n(9) A minimum formula— 2 × net income"}, False),
        ({"more": "\n3\nThe maximum kite credit is $9,000."}, False),
        ({"more": "\n3\nThe credit is paid only if the person asks."}, True),
        # Not read whole: another name, a fraction, a function, a hyphen for a minus.
        ({"printed": PRINTED.replace("net income", "income")}, False),
        ({"printed": "net income\n−\ngifts"}, False),
        ({"printed": "net income (gifts)"}, False),
        ({"printed": "net income - gifts"}, False),
        ({"printed": "net income − presents"}, False),
    ],
)
def test_only_a_text_that_is_understood_is_read(words, read):
    assert read == (_read(**words) is not None)


def test_what_is_read():
    gifts = "whānau in-kind gifts is, for a year, $1,000.50"
    printed = "net income × 1,000 ÷ 2 + prescribed amount − whānau in-kind gifts"
    found = _read(printed=printed, gifts=gifts)
    spelled = "net_income * 1000 / 2 + prescribed_amount - whanau_in_kind_gifts"
    assert ast.unparse(found.formula) == spelled
    stated = {"whanau_in_kind_gifts": Decimal("1000.50"), "prescribed_amount": 36000}
    assert found.stated == stated
    assert found.sections == {"net_income": f"{ACT}ke-3"}
    assert _read(ITEM).sections == found.sections
    assert _read(_text()[1].replace("\nb\n", "\n(b) ")).sections == found.sections
    plain = _read(item=ITEM.replace("KE 3", "33B"))
    assert plain.sections == {"net_income": f"{ACT}33b"}
    assert _read(citation="us/statute/99/section/9") is None
    assert _read(citation=f"{ACT}ke-3/2") is None


def _met(
    rules, cases, imported=NAMES["N"], provider=KE_3, law=None, income=6000, **words
):
    """Whether a module gives the printed formula.

    ``rules`` have their formulas, and a case the gifts and what the rules give.
    """
    record = SimpleNamespace(values=lambda *_: ({imported: Decimal(income)}, {}))
    others = {name: 1 for name in ("net_income", "regifts") if name != imported}
    shown = [
        {
            "period": 2027,
            "input": {"gifts": gifts, NAMES["W"]: 26, **others},
            "output": results,
        }
        for gifts, results in cases
    ]
    return gives_the_printed_formula(
        _read(**words),
        exports=_exports([("ke-3", imported), ("ke-4", "gift_value")], provider)[1],
        rules=rules,
        asserted_by_rule={n: [c for c in shown if n in c["output"]] for n in rules},
        formula_environment={"prescribed_amount": 36000, "weeks_in_year": 52}
        | (law or {}),
        evidence=record if income else None,
        content="",
    )


STEPS = {"rest": "P - N - G", "credit": "rest * W / Y"}
FIRST = {"rest": 29990, "credit": 14995}


@pytest.mark.parametrize(
    ("formulas", "cases", "met"),
    [
        (STEPS, [(10, FIRST)], True),
        (STEPS | {"credit": "rest / Y"}, [(10, FIRST)], False),
        ({"credit": RIGHT, "is_paid": "credit > 0"}, [(10, FIRST)], True),
        # Every case has to give the formula or zero, and one the formula.
        (
            {"credit": f"if G > 5: {RIGHT} else: 0"},
            [(10, FIRST), (4, {"credit": 0})],
            True,
        ),
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [(10, FIRST)], True),
        ({"credit": f"if G > 5: {RIGHT} else: N"}, [(10, FIRST)], False),
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [(4, {"credit": 0})], False),
        (
            {"credit": f"if G > 5: {RIGHT} else: {WITHOUT}"},
            [(10, FIRST), (4, {"credit": 17998})],
            False,
        ),
        # So has every amount: one without the item, with an input for it, and one that
        # no case shows, or that is a step in one case and an amount in another.
        ({"credit": RIGHT, "other": WITHOUT}, [(10, FIRST | {"other": 17995})], False),
        (
            {"credit": RIGHT.replace("N", "net_income")},
            [(10, {"credit": 17994.5})],
            False,
        ),
        ({"credit": RIGHT, "unshown": RIGHT}, [(10, FIRST)], False),
        (
            {"credit": "(P - N - own_gifts) * W / Y", "own_gifts": "G + G"},
            [(10, {"credit": 14990})],
            False,
        ),
        (
            {
                "credit": "if G > 5: N else: 0",
                "worked": f"if G > 5: {RIGHT} else: credit",
            },
            [(10, {"credit": 6000, "worked": 14995}), (4, {"credit": 0, "worked": 0})],
            False,
        ),
        # An input that isn't a printed one.
        ({"credit": RIGHT.replace("G", "regifts")}, [(10, {"credit": 14999.5})], False),
    ],
)
def test_every_amount_in_every_case_is_the_formula(formulas, cases, met):
    rules = {
        name: _rule(name, formula, dtype="Judgment" if name == "is_paid" else "Text")
        for name, formula in formulas.items()
    }
    assert met == _met(rules, cases)


@pytest.mark.parametrize(
    ("change", "met"),
    [
        ({}, True),
        # A condition on the import can't be read without the record of the engine.
        ({"formula": f"if N < P: {RIGHT} else: 0"}, True),
        ({"formula": f"if N < P: {RIGHT} else: 0", "income": None}, False),
        # A step of the other section, and one of two amounts with the item's name.
        ({"imported": "wages_part"}, False),
        (
            {
                "imported": "net_income",
                "provider": {"net_income": "a", "weekly_net_income": "b"},
            },
            True,
        ),
        (
            {
                "imported": "weekly_net_income",
                "provider": {"net_income": "a", "weekly_net_income": "b"},
            },
            False,
        ),
        (
            {
                "imported": "weekly_net_income",
                "provider": {"weekly_net_income": "a", "yearly_net_income": "b"},
            },
            False,
        ),
        # The list says $36,000.
        ({"law": {"prescribed_amount": 52}}, False),
    ],
)
def test_the_import_and_the_numbers_are_those_of_the_text(change, met):
    change = dict(change)
    formula = change.pop("formula", RIGHT).replace("N", change.get("imported", "N"))
    rules = {"credit": _rule("credit", formula)}
    assert met == _met(rules, [(10, FIRST)], **change)


def test_a_rounding_that_changes_the_amount_is_no_printed_step():
    """With gifts of 9 the formula gives 14,995.50."""
    rule = _rule("credit", RIGHT) | {"rounding": "ceil", "unit": "NZD"}
    units = [{"name": "NZD", "kind": "currency", "minor_units": 0}]
    payload = sc._bind_currency_rounding_rules({"units": units, "rules": [rule]})
    rules = {"credit": payload["rules"][0]}
    assert not _met(rules, [(9, {"credit": 14996})])
    assert _met(rules, [(10, {"credit": 14995})])


def test_two_items_of_other_sections_need_both_imports():
    words = {"gifts": "gifts are the gifts, calculated under section KE 4"}
    provider = KE_3 | {"gift_value": "a", "value_of_gifts": "b"}
    for gifts, met in (("value_of_gifts", True), ("gift_value", False), ("G", False)):
        rules = {"credit": _rule("credit", RIGHT.replace("G", gifts))}
        exports = _exports([*FROM_KE_3, ("ke-4", gifts)], provider)[1]
        case = {"input": {"gifts": 10, NAMES["W"]: 26}, "output": FIRST, "period": 2027}
        assert met == gives_the_printed_formula(
            _read(**words),
            exports=exports,
            rules=rules,
            asserted_by_rule={"credit": [case]},
            formula_environment={"prescribed_amount": 36000, "weeks_in_year": 52},
            evidence=None,
            content="",
        )
