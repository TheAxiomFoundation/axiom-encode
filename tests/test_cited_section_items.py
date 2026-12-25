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
from axiom_encode.harness.cited_section_items import cited_items, uses_the_import
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.publisher_spans import parse_publisher_spans

ACT = "nz/statute/act/public/1999/0042/section/"
MODULES = "nz:statutes/act/public/1999/0042/section/"
PRINTED = "(prescribed amount − net income − gifts) × weekly periods ÷ 52"
ITEM = "net income is the net income, calculated using the formula in section KE 3"
GIFTS = "gifts is the value of the kites that the person gave away"
# The formulas below have a letter for each name, and N is the import. It is 6,000, the
# gifts are 10 and the weeks 26: (36,000 − 6,000 − 10) × 26 ÷ 52 = 14,995.
NAMES = {
    "P": "prescribed_amount",
    "N": "family_scheme_income",
    "G": "gifts",
    "W": "kite_credit_weekly_periods",
    "Y": "weeks_in_year",
}
RIGHT = "(P - N - G) * W / Y"
WITHOUT = "(P - G) * W / Y"
FROM_KE_3 = (("ke-3", NAMES["N"]),)
KE_3 = {"family_scheme_income": "wages_part + benefits", "wages_part": "wages"}


def _text(printed=PRINTED, item=ITEM, gifts=GIFTS):
    lead = "1\nThe kite credit for a year is calculated using the formula—\n"
    items = f"a\nprescribed amount is $36,000:\nb\n{item}:\nc\n{gifts}:\nd\n"
    weeks = "weekly periods is the number of whole weeks in the year."
    return f"{lead}{printed}.\n", f"In the formula,—\n{items}{weeks}"


def _rule(name, formula, words=(), section="ke-1", dtype="Money", kind="derived"):
    atoms = [
        {
            **{"path": "versions[0].formula", "kind": "formula"},
            "source": {"corpus_citation_path": ACT + section, "excerpt": excerpt},
        }
        for excerpt in words
    ]
    about = {"entity": "Person", "period": "Year"} if kind == "derived" else {}
    dtype = "Judgment" if name.startswith("is_") else dtype
    formula = re.sub(r"\b[PNGWY]\b", lambda letter: NAMES[letter[0]], formula)
    return {
        **{"name": name, "kind": kind, **about, "dtype": dtype},
        "metadata": {"proof": {"atoms": atoms}},
        "versions": [{"effective_from": "2026-04-01", "formula": formula}],
    }


def _exports(imports):
    """The imports, each from the made-up module of a section."""
    refs = {name: f"{MODULES}{section}#{name}" for section, name in imports}
    exports = []
    for section, name in imports:
        rules = [_rule(n, formula, (), section) for n, formula in KE_3.items()]
        rules.append(_rule("income_limit", "9000", (), section, kind="parameter"))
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
        "module": {"source_verification": {"corpus_citation_path": f"{ACT}ke-1"}},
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
        corpus_citation_path=f"{ACT}ke-1",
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
        publisher_spans=parse_publisher_spans(
            marks, body=text, citation_path=f"{ACT}ke-1"
        ),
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
        (f"ceil({RIGHT})", 14995, False),
        # No case gives the amount.
        (RIGHT, None, False),
    ],
)
def test_the_credit_is_the_printed_formula_with_the_import(credit, result, met):
    found = _asked({"credit": (credit, result)})
    assert met == (not found)
    if not met:
        assert "In the formula,—" in found[-1].evidence
        assert f"import its amount from `{MODULES}ke-3`" in found[-1]


GATED = {"sum": (RIGHT, 14995), "credit": ("if G > 5: sum else: 0", 14995)}
TWO_CASES = [({}, {}), ({"gifts": 4}, {"sum": 14998, "credit": 0})]


@pytest.mark.parametrize(
    ("rules", "cases", "imports", "met"),
    [
        (GATED, TWO_CASES, FROM_KE_3, True),
        # An input, another section, and a step or a limit of section KE 3.
        ({"credit": (RIGHT, 14995)}, [({NAMES["N"]: 6000}, {})], (), False),
        (GATED, [({NAMES["N"]: 6000}, {})], (), False),
        (GATED, TWO_CASES, [("ke-4", NAMES["N"])], False),
        *(
            (
                {"credit": (RIGHT.replace("N", name), 14995)},
                [],
                [("ke-3", name)],
                False,
            )
            for name in ("wages_part", "income_limit")
        ),
        # Another item has a step of its own, whether or not a case shows it.
        *(
            (
                {
                    "kite_gifts": ("G + G", shown),
                    "credit": ("(P - N - kite_gifts) * W / Y", 14990),
                },
                [],
                FROM_KE_3,
                False,
            )
            for shown in (20, None)
        ),
        # As before, the case of a second rule can show the list. This is right if the
        # section limits the credit, and wrong if the credit leaves the item out.
        (
            {"sum": (RIGHT, 14995), "credit": ("min(sum, P)", 14995)},
            [],
            FROM_KE_3,
            True,
        ),
        ({"spare": (RIGHT, 14995), "credit": (WITHOUT, 17995)}, [], FROM_KE_3, True),
    ],
)
def test_a_module_that_uses_the_import_is_never_asked_for_more(
    rules, cases, imports, met
):
    found = _asked(rules, *cases, imports=imports)
    assert met == (not found)
    assert met or "import its amount from" in found[-1]


@pytest.mark.parametrize(
    ("rules", "gifts", "recorded", "use"),
    [
        ({"rest": "P - N - G", "credit": "rest * W / Y"}, [10], True, True),
        ({"rest": "P - N - G", "credit": "rest / Y"}, [10], True, None),
        ({"credit": RIGHT, "is_paid": "credit > 0"}, [10], True, True),
        # Which branch a case reaches is known only from the value of the import.
        ({"credit": f"if N < P: {RIGHT} else: 0"}, [10], True, True),
        ({"credit": f"if N < P: {RIGHT} else: 0"}, [10], False, None),
        ({"credit": f"if N < P: {WITHOUT} else: 0"}, [10], True, False),
        ({"credit": f"if G > 5 or N > 5: {RIGHT} else: 0"}, [10, 4], True, True),
        ({"credit": f"if G > 5 or N > 5: {RIGHT} else: 0"}, [10, 4], False, None),
        # Every case has to give the printed formula or zero, and one the formula.
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [10, 4], True, True),
        ({"credit": f"if G > 5: {RIGHT} else: 0"}, [4], True, False),
        ({"credit": f"if G > 5: {RIGHT} else: {WITHOUT}"}, [10, 4], True, None),
        # So has every amount: one without the item, with an input in its place, with
        # an input that isn't a printed one, and one that no case shows.
        ({"credit": RIGHT, "other": WITHOUT}, [10], True, None),
        (
            {"credit": RIGHT, "other": RIGHT.replace("N", "net_income")},
            [10],
            True,
            None,
        ),
        ({"credit": RIGHT.replace("G", "regifts")}, [10], True, None),
        ({"credit": RIGHT, "unshown": RIGHT}, [10], True, None),
    ],
)
def test_every_amount_in_every_case_is_the_formula(rules, gifts, recorded, use):
    record = SimpleNamespace(values=lambda *_: ({NAMES["N"]: Decimal(6000)}, {}))
    results = {"rest": 29990, "credit": 14995, "other": 1, "is_paid": "holds"}
    facts = {NAMES["W"]: 26, "net_income": 1, "regifts": 1}
    cases = [
        {
            "period": 2027,
            "input": {"gifts": value, **facts},
            "output": {name: results[name] for name in rules if name in results},
        }
        for value in gifts
    ]
    formula, items = _text()
    assert use is uses_the_import(
        cited_items(items, f"{ACT}ke-1", formula + items),
        exports=_exports(FROM_KE_3)[1],
        rules={name: _rule(name, text) for name, text in rules.items()},
        asserted_by_rule={name: cases for name in rules if name in results},
        formula_environment={"prescribed_amount": 36000, "weeks_in_year": 52},
        evidence=record if recorded else None,
        content="",
    )


@pytest.mark.parametrize(
    ("name", "met"), [("pilot_income", True), ("pilot_net_income", False)]
)
def test_a_name_stands_for_the_longest_printed_name_that_it_ends_with(name, met):
    words = {
        "printed": "net income − income",
        "gifts": "income is the income of the pilot",
    }
    found = _asked({"credit": (f"N - {name}", 5999)}, ({name: 1}, {}), **words)
    assert met == (not found)


@pytest.mark.parametrize(
    ("words", "read"),
    [
        ({"item": f"{ITEM}, for the period that contains the year, of— her"}, True),
        ({"item": ITEM.replace("using the formula in", "under")}, True),
        ({"item": f"{ITEM}, less $500"}, False),
        ({"item": f"{ITEM}, if the person asks"}, False),
        ({"item": f"{ITEM}, or nil"}, False),
        ({"item": f"{ITEM}(2)"}, False),
        ({"item": f"{ITEM} or KE 4"}, False),
        ({"item": f"{ITEM}, KE 4 or KE 5"}, False),
        ({"item": f"{ITEM} of the Tax Act 1994"}, False),
        ({"item": ITEM.replace("KE 3", "KE 1")}, False),
        ({"item": "a sum calculated under section KE 3 gives net income"}, False),
        ({"gifts": "gifts is the gifts, calculated under section KE 3"}, False),
        ({"gifts": "gifts is one-third of the value of the kites"}, False),
        ({"gifts": "gifts is the difference between the kites and the balls"}, False),
        ({"gifts": "the gifts are the value of the kites"}, False),
        ({"gifts": "gifts of kites are the value of the kites"}, False),
        ({"printed": f"{PRINTED}, rounded down"}, False),
        ({"printed": PRINTED.replace("net income", "income")}, False),
    ],
)
def test_a_list_that_says_more_is_read_as_before(words, read):
    found = _asked({"credit": (RIGHT, 14995)}, **words)
    assert read == (not found)
    assert "Another section works out" not in str(found)


@pytest.mark.parametrize(
    ("printed", "read"),
    [
        ("net income + gifts × 1,000.5", "net_income + gifts * 1000.5"),
        ("net income − (gifts ÷ 2)", "net_income - gifts / 2"),
        ("gifts × 2", None),
        # A fraction, words between, and two such formulas.
        ("net income\n−\ngifts", None),
        ("net income − gifts\n52", None),
        ("net income - gifts", None),
        ("net income (gifts)", None),
        ("net income − gifts%", None),
        ("net income − gifts: less 5", None),
        ("net income − gifts.\nOr the formula: gifts − net income", None),
    ],
)
def test_a_formula_is_read_whole_or_not_at_all(printed, read):
    formula, items = _text(printed)
    for lead, listed in [
        (formula, items),
        (formula, items.replace("\na\n", " ").replace("\nb\n", " ")),
        (formula, items.replace("\nb\n", "\n(b) ").replace(":\nc", "; and\nc")),
        (
            formula.replace("calculated using the formula", "this. The formula is"),
            items,
        ),
    ]:
        found = cited_items(listed, f"{ACT}ke-1", lead + listed)
        assert read == (found and ast.unparse(found.formula))
        assert not found or [*found.sections] == ["net_income"]
    assert cited_items(items, "us/statute/99/section/9", formula + items) is None
