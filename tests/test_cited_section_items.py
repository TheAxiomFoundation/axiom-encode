"""An item of a formula that another section of the Act works out (#2881).

The Act, the modules and the cases are made up, and the amounts worked out by hand.
"""

import hashlib
from decimal import Decimal
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.cited_section_items import uses_amounts_of
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport

ACT = "nz/statute/act/public/1999/0042/section/"
MODULES = "nz:statutes/act/public/1999/0042/section/"
PRINTED = (
    "The formula is— (prescribed amount − net income − gifts) × weekly periods ÷ 52."
)
ITEM = "net income is the net income, calculated using the formula in section KE 3"
GIFTS = "gifts is the value of the kites that the person gave away"
# Net income is 6,000 and gifts 10, over 26 weeks: (36,000 − 6,000 − 10) × 26 ÷ 52 is
# 14,995. Without the net income it is 17,995.
RIGHT = "(prescribed_amount - net_income - gifts) * weeks / weeks_in_year"
WITHOUT = "(prescribed_amount - gifts) * weeks / weeks_in_year"
CREDIT = {"credit": (RIGHT, 14995)}
LAW = {"prescribed_amount": 36000, "weeks_in_year": 52}
KE_3 = {"net_income": "wages_part + benefits", "wages_part": "wages"}


def _rule(name, formula, words, section="ke-1", dtype="Money", kind="derived"):
    atoms = [
        {
            **{"path": "versions[0].formula", "kind": "formula"},
            "source": {"corpus_citation_path": ACT + section, "excerpt": excerpt},
        }
        for excerpt in words
    ]
    about = {"entity": "Person", "period": "Year"} if kind == "derived" else {}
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


def _asked(
    rules=CREDIT, *, item=ITEM, gifts=GIFTS, imports=(("ke-3", "net_income"),), **given
):
    """The findings that no case shows a clause, for one module and its one case.

    ``rules`` gives each output its formula and its result, and ``given`` the facts
    beside gifts and weeks.
    """
    items = f"In the formula,— prescribed amount is $36,000: {item}: {gifts}."
    refs, exports = _exports(imports)
    declared = [
        _rule("prescribed_amount", "36000", (items,), kind="parameter"),
        _rule("weeks_in_year", "52", (PRINTED,), dtype="Count", kind="parameter"),
        *(_rule(n, f, (PRINTED, items)) for n, (f, _) in rules.items()),
    ]
    for rule in declared:
        for name in refs.keys() & sc._formula_read_names(
            rule["versions"][0]["formula"]
        ):
            link = {"target": refs[name], "output": name, "hash": "sha256:" + "0" * 64}
            atom = {"path": "versions[0].formula", "kind": "import", "import": link}
            rule["metadata"]["proof"]["atoms"].append(atom)
    facts = {"gifts": 10, "weeks": 26, **given}
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": f"{ACT}ke-1"}},
        "imports": [*refs.values()],
        "inputs": [
            {"name": name, "entity": "Person", "dtype": "Money"} for name in facts
        ],
        "rules": declared,
    }
    case = {
        "period": {
            "period_kind": "tax_year",
            "start": "2026-04-01",
            "end": "2027-03-31",
        },
        "input": {f"{MODULES}ke-1#input.{name}": v for name, v in facts.items()},
        "output": {f"{MODULES}ke-1#{n}": v for n, (_, v) in rules.items() if v},
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        f"{PRINTED}\n{items}",
        corpus_citation_path=f"{ACT}ke-1",
        test_cases=[case],
        imported_export_bindings=exports,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    check = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    return [issue for issue in issues if getattr(issue, "check", None) == check]


@pytest.mark.parametrize(
    ("rules", "text"),
    [
        (CREDIT, {}),
        ({"credit": (f"max(0, {RIGHT})", 14995)}, {}),
        ({"amount": (RIGHT, 14995), "credit": ("amount", 14995)}, {}),
        (
            CREDIT,
            {"item": f"{ITEM}, for the period that contains the year, of— the person"},
        ),
        (CREDIT, {"item": ITEM.replace("using the formula in", "under")}),
    ],
)
def test_a_list_is_met_by_the_import_of_its_item(rules, text):
    assert not _asked(rules, **text)


@pytest.mark.parametrize(
    ("rules", "module"),
    [
        # An input, an amount of another section, and a part of the amount of KE 3.
        (CREDIT, {"imports": (), "net_income": 6000}),
        (CREDIT, {"imports": (("ke-4", "net_income"),)}),
        (
            {"credit": (RIGHT.replace("net_income", "wages_part"), 15495)},
            {"imports": (("ke-3", "wages_part"),)},
        ),
        # The amount leaves the item out, or has it only times zero or in a condition.
        ({"credit": (WITHOUT, 17995)}, {}),
        ({"credit": (RIGHT.replace("net_income", "net_income * 0"), 17995)}, {}),
        ({"credit": (f"if net_income > 0: {WITHOUT} else: 0", 17995)}, {}),
        # Only a spare rule reads it, the credit goes past it, or no case asserts it.
        (
            {
                "credit": (RIGHT.replace("net_", "own_"), 14995),
                "spare": ("net_income", 6000),
            },
            {"own_income": 6000},
        ),
        (
            {
                "before": (WITHOUT, 17995),
                "amount": (f"if before > 0: {RIGHT} else: 0", 14995),
                "credit": ("before", 17995),
            },
            {},
        ),
        ({"credit": (RIGHT, None)}, {}),
    ],
)
def test_any_other_module_keeps_the_demand(rules, module):
    (*_, found) = _asked(rules, **module)
    assert found.evidence.startswith("In the formula,—")
    assert f"import its amount from `{MODULES}ke-3`" in found


@pytest.mark.parametrize(
    "text",
    [
        {"item": f"{ITEM}, less $500"},
        {"item": f"{ITEM}, if the person asks"},
        {"item": f"{ITEM}, or nil"},
        {"item": f"{ITEM}(2)"},
        {"item": f"{ITEM} or KE 4"},
        {"item": f"{ITEM} of the Tax Act 1994"},
        {"item": ITEM.replace("KE 3", "KE 1")},
        {
            "item": "a person with an amount calculated under section KE 3 has net income"
        },
        {"gifts": "gifts is the value, calculated using the formula in section KE 5"},
    ],
)
def test_a_list_that_says_more_keeps_the_demand(text):
    assert _asked(**text)[-1].evidence.startswith("In the formula,—")


@pytest.mark.parametrize(
    ("formula", "recorded", "uses"),
    [
        (f"if net_income < prescribed_amount: {RIGHT} else: 0", True, True),
        (f"if net_income < prescribed_amount: {RIGHT} else: 0", False, False),
        (f"if net_income < prescribed_amount: {WITHOUT} else: 0", True, False),
    ],
)
def test_the_record_of_the_engine_settles_a_condition(formula, recorded, uses):
    """Which branch a case reaches is known only from the value of the import."""
    record = SimpleNamespace(values=lambda *_: ({"net_income": Decimal(6000)}, {}))
    case = {
        "period": 2027,
        "input": {"gifts": 10, "weeks": 26},
        "output": {"credit": 1},
    }
    shown = uses_amounts_of(
        (f"{ACT}ke-3",),
        exports=_exports((("ke-3", "net_income"),))[1],
        rules={"credit": _rule("credit", formula, ())},
        asserted_by_rule={"credit": [case]},
        formula_environment=LAW,
        evidence=record if recorded else None,
        content="",
    )
    assert shown == uses
