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


def _asked(rules, *cases, imports=FROM_KE_3, record=None, **words):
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
        execution_evidence=record,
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
        (f"max({RIGHT}, G)", 14995, False),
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


def test_the_record_of_the_engine_reaches_the_check(monkeypatch):
    record = SimpleNamespace(
        bound=lambda *_: True, values=lambda *_: None, root_relative="ke-1.yaml"
    )

    def spy(_items, *, evidence, **_given):
        assert evidence is record
        raise StopAsyncIteration

    monkeypatch.setattr(sc, "gives_the_printed_formula", spy)
    with pytest.raises(StopAsyncIteration):
        _asked({"credit": (RIGHT, 14995)}, record=record)


@pytest.mark.parametrize(
    "words",
    [
        {"item": f"{ITEM}, for a tax period containing the year, of— i the person"},
        {"item": f"{ITEM} (Family scheme income) of the person"},
        {"item": "net income means the amount computed under section KE 3"},
        {"item": f"{ITEM}, for the year", "gifts": "gifts are what she gave"},
        {"item": ITEM.replace(" the net", " the amount of the net")},
        {"more": "\n3\nThe credit is paid only if the person asks."},
    ],
)
def test_the_text_of_an_item_is_understood(words):
    assert _read(**words).sections == {"net_income": f"{ACT}ke-3"}


WORDS_BEHIND = (
    *(", less $500", ", if she asks", ", or nil", "(2)", " or KE 4", " , KE 4"),
    *(" or section KE 4", " of the Tax Act 1994", " of Part 52 of the Tax Act"),
    *(", to a ceiling of $5,000", ", at 40 cents in the dollar", ", rounded down"),
    *(", in proportion to the days", ", adjusted under section KE 4"),
    " for a person and under section KE 4 for a couple",
)
OTHER_GIFTS = (
    "is the gifts, calculated using the formula in section KE 3",
    "is the value of the kites, at 40 cents in the dollar",
    "is the value of 2 kites that the person gave away",
    "is the difference between the kites and the balls",
    "is the value of the kites after deducting the balls",
    "is one-third of the value of the kites",
    "is the value of the kites, but no more than their price",
    "of kites are the value of the kites",
)
# The formula goes on, or it lacks the item, or it isn't read whole: a name that the list
# lacks, a fraction, a function, a percentage, and a hyphen for a minus.
OTHER_FORMULAS = (
    f"{PRINTED}; and the result is halved",
    f"{PRINTED}. The result is halved",
    f"{PRINTED}.\nAnother formula— {PRINTED}",
    PRINTED.replace("− net income", "− gifts"),
    PRINTED.replace("− gifts", "− presents"),
    PRINTED.replace(" ÷ ", "\n−\n"),
    PRINTED.replace("− gifts", "(gifts)"),
    PRINTED.replace("52", "52%"),
    PRINTED.replace("− gifts", "- gifts"),
)
CONDITIONS = (
    "if unless except when where while until only but not no nil zero provided however "
    "instead otherwise without ignoring disregarding treating calculated computed "
    "determined"
).split()
# The section prints another step or a limit elsewhere.
ELSEWHERE = (
    *(f"The credit has a {word}." for word in ("limit", "ceiling", "cap", "share")),
    *(f"The {word} credit is set yearly." for word in ("maximum", "minimum")),
    *(f"The credit is {word}." for word in ("rounded", "adjusted", "proportional")),
    *(f"The person gets {word} of it." for word in ("most", "at least one")),
    "The person gets half.",
    *(
        f"There is a levy of {word}."
        for word in ("$5", "5%", "one percent", "a dollar")
    ),
    "The credit is paid to the nearest hundred.",
    "The credit is multiplied by the rate.",
)


@pytest.mark.parametrize(
    "words",
    [
        *({"item": ITEM + more} for more in WORDS_BEHIND),
        {"item": ITEM.replace("KE 3", "KE 1")},
        {"item": ITEM.replace("the net income", "half the net income")},
        {"item": "a sum calculated under section KE 3 gives net income"},
        *({"gifts": f"gifts {text}"} for text in OTHER_GIFTS),
        *({"gifts": f"{GIFTS}, {word} so"} for word in CONDITIONS),
        *({"printed": printed} for printed in OTHER_FORMULAS),
        *({"more": f"\n3\n{sentence}"} for sentence in ELSEWHERE),
        {"citation": "us/statute/99/section/9"},
        {"citation": f"{ACT}ke-3/2"},
    ],
)
def test_any_other_text_is_read_as_before(words):
    assert _read(**words) is None


def test_what_is_read():
    gifts = "whānau in-kind gifts is, for a year, $1,000.50"
    printed = "net income × 1,000.5 ÷ 2 + prescribed amount − whānau in-kind gifts"
    found = _read(printed=printed, gifts=gifts)
    spelled = "net_income * 1000.5 / 2 + prescribed_amount - whanau_in_kind_gifts"
    assert ast.unparse(found.formula) == spelled
    stated = {"whanau_in_kind_gifts": Decimal("1000.50"), "prescribed_amount": 36000}
    assert found.stated == stated
    assert found.sections == {"net_income": f"{ACT}ke-3"}
    assert _read(ITEM).sections == found.sections
    formula, items = _text()
    assert _read(items.replace("\nb\n", "\n(b) ")).sections == found.sections
    lead = formula.replace("calculated using the formula", "as follows. The formula is")
    assert cited_items(items, OWN, lead + items).sections == found.sections
    plain = _read(item=ITEM.replace("KE 3", "33B"))
    assert plain.sections == {"net_income": f"{ACT}33b"}


def _met(
    rules, cases, provider=KE_3, law=None, income=6000, imports=FROM_KE_3, **words
):
    """Whether a module gives the printed formula.

    ``rules`` are rules or their formulas, and a case has the gifts and the results.
    """
    recorded = {name: Decimal(income or 0) for _section, name in imports}
    others = {"net_income": 1, "regifts": 1, "pilot_income": 1}
    facts = {NAMES["W"]: 26} | {n: v for n, v in others.items() if n not in recorded}
    shown = [
        {"period": 2027, "input": {"gifts": gifts, **facts}, "output": results}
        for gifts, results in cases
    ]
    return gives_the_printed_formula(
        _read(**words),
        exports=_exports(imports, provider)[1],
        rules={
            name: _rule(name, rule, dtype="Judgment" if name == "is_paid" else "Text")
            if isinstance(rule, str)
            else rule
            for name, rule in rules.items()
        },
        asserted_by_rule={n: [c for c in shown if n in c["output"]] for n in rules},
        formula_environment={"prescribed_amount": 36000, "weeks_in_year": 52}
        | (law or {}),
        evidence=SimpleNamespace(values=lambda *_: (recorded, {})) if income else None,
        content="",
    )


FIRST = {"rest": 29990, "credit": 14995}
ZERO = (4, {"credit": 0})


@pytest.mark.parametrize(
    ("rules", "cases", "met"),
    [
        ({"rest": "P - N - G", "credit": "rest * W / Y"}, [(10, FIRST)], True),
        ({"rest": "P - N - G", "credit": "rest / Y"}, [(10, FIRST)], False),
        ({"credit": RIGHT, "is_paid": "credit > 0"}, [(10, FIRST)], True),
        ({"is_paid": "G > 5"}, [(10, {"is_paid": "holds"})], False),
        # Every branch but a zero is reached, and gives the formula in every case.
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [(10, FIRST), ZERO], True),
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [(10, FIRST)], True),
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [ZERO], False),
        ({"credit": f"if G > 5: {RIGHT} else: N"}, [(10, FIRST)], False),
        (
            {"credit": f"if G > 5: {RIGHT} else: {WITHOUT}"},
            [(10, FIRST), (4, {"credit": 17998})],
            False,
        ),
        # So does every amount: one without the item, one with an input for it or for
        # another name, one that no case shows, and one that is a step only in one case.
        ({"credit": RIGHT, "rest": "P - G"}, [(10, FIRST | {"rest": 35990})], False),
        (
            {"credit": RIGHT.replace("N", "net_income")},
            [(10, {"credit": 17994.5})],
            False,
        ),
        ({"credit": RIGHT.replace("G", "regifts")}, [(10, {"credit": 14999.5})], False),
        ({"credit": RIGHT, "unshown": RIGHT}, [(10, FIRST)], False),
        (
            {
                "credit": "if G > 5: N else: 0",
                "rest": f"if G > 5: {RIGHT} else: credit",
            },
            [(10, {"credit": 6000, "rest": 14995}), (4, {"credit": 0, "rest": 0})],
            False,
        ),
    ],
)
def test_every_amount_in_every_case_is_the_formula(rules, cases, met):
    assert met == _met(rules, cases)


TWO = {"net_income": "a", "weekly_net_income": "b"}


@pytest.mark.parametrize(
    ("change", "met"),
    [
        ({}, True),
        # A condition on the import can't be read without the record of the engine.
        ({"credit": f"if N < P: {RIGHT} else: 0"}, True),
        ({"credit": f"if N < P: {RIGHT} else: 0", "income": None}, False),
        # Another section, a step of this one, and one of two amounts with the name.
        ({"section": "ke-4"}, False),
        ({"name": "wages_part"}, False),
        ({"name": "net_income", "provider": TWO}, True),
        ({"name": "weekly_net_income", "provider": TWO}, False),
        (
            {
                "name": "weekly_net_income",
                "provider": {"yearly_net_income": "a", "weekly_net_income": "b"},
            },
            False,
        ),
        ({"name": "weekly_net_income", "provider": {"weekly_net_income": "b"}}, True),
        # The list says $36,000.
        ({"law": {"prescribed_amount": 52}}, False),
        # The import ends with two printed names, and stands for the longer one.
        (
            {
                "credit": "P - N - pilot_income",
                "printed": "prescribed amount − net income − income",
                "gifts": "income is the income of the pilot",
            },
            True,
        ),
    ],
)
def test_the_import_and_the_numbers_are_those_of_the_text(change, met):
    given = {"credit": RIGHT, "section": "ke-3", "name": NAMES["N"]} | change
    credit, imports = given.pop("credit"), [(given.pop("section"), given.pop("name"))]
    rules = {"credit": credit.replace("N", imports[0][1])}
    assert met == _met(rules, [(10, FIRST)], imports=imports, **given)


@pytest.mark.parametrize(("gifts", "met"), [("value_of_gifts", True), ("G", False)])
def test_two_items_of_other_sections_need_both_imports(gifts, met):
    words = {"gifts": "gifts are the gifts, calculated under section KE 4"}
    imports = [*FROM_KE_3, ("ke-4", "value_of_gifts")]
    rules = {"credit": RIGHT.replace("G", gifts)}
    provider = KE_3 | {"value_of_gifts": "given"}
    # Both imports are 6,000: (36,000 − 6,000 − 6,000) × 26 ÷ 52 = 12,000.
    case = (10, {"credit": 12000 if met else 14995})
    assert met == _met(rules, [case], imports=imports, provider=provider, **words)


def test_a_rounding_that_changes_the_amount_is_no_printed_step():
    """With gifts of 9 the formula gives 14,995.50."""

    def rounded(name, formula):
        rule = _rule(name, formula) | {"rounding": "ceil", "unit": "NZD"}
        units = [{"name": "NZD", "kind": "currency", "minor_units": 0}]
        payload = sc._bind_currency_rounding_rules({"units": units, "rules": [rule]})
        return payload["rules"][0]

    credit = {"credit": rounded("credit", RIGHT)}
    assert _met(credit, [(10, FIRST)])
    assert not _met(credit, [(9, {"credit": 14996})])
    # A rounded step isn't written out.
    rules = {"own_gifts": rounded("own_gifts", "G + G")}
    rules["credit"] = RIGHT.replace("G", "own_gifts")
    assert not _met(rules, [(10, {"credit": 14990, "own_gifts": 20})])


def test_a_version_or_a_tree_that_no_case_shows(monkeypatch):
    rule, later = _rule("credit", RIGHT), _rule("credit", WITHOUT)["versions"][0]
    first = rule["versions"][0] | {"effective_to": "2027-03-31"}
    later["effective_from"] = "2027-04-01"
    assert _met({"credit": rule | {"versions": [first]}}, [(10, FIRST)])
    assert not _met({"credit": rule | {"versions": [first, later]}}, [(10, FIRST)])
    monkeypatch.setattr(sc, "_formula_structural_leaves", lambda _formula: None)
    assert not _met({"credit": rule}, [(10, FIRST)])
